"""/eval 对外接口层。

契约（与 README / schemas/openapi.yaml 一致）：
    POST /eval/run            跑一批评测：通过率、分桶分布、judge 版本
    POST /eval/calibrate      judge 校准：双盲 + 分层抽样 + κ + 偏差探测
    GET  /eval/judge/status   judge 现在能不能信
    POST /eval/gate/check     候选版本 -> 放行 / 拦截 / 需人工
"""

from __future__ import annotations

import asyncio
from collections import defaultdict
from datetime import datetime, timezone

from fastapi import APIRouter, Depends, HTTPException

from app.api.deps import Container, get_container
from app.api.schemas import (
    CalibrateRequest,
    EvalRunRequest,
    GateCheckRequest,
    InvalidateRequest,
)
from app.core.errors import InsufficientDataError
from app.core.logging import get_trace_id
from app.domain.report import (
    BucketSummary,
    CalibrationReport,
    EvalRunResult,
    GateDecision,
    JudgeStatus,
)
from app.domain.sample import EvalSample
from app.domain.score import JudgeScore
from app.services.calibration import build_calibration_report
from app.services.gate import evaluate_gate
from app.services.sampling import stratified_sample
from app.store.seed import load_golden_cases, load_probe_pairs

router = APIRouter(prefix="/eval", tags=["eval"])


# ---------------- helpers ----------------
def _apply_filters(samples: list[EvalSample], req: EvalRunRequest) -> list[EvalSample]:
    pool = list(samples)
    if req.agent_version:
        pool = [s for s in pool if s.agent_version == req.agent_version]
    if req.filters:
        allowed = set(EvalSample.model_fields)
        for key, value in req.filters.items():
            if key not in allowed:
                raise HTTPException(400, f"未知过滤字段：{key}，可用字段：{sorted(allowed)}")
            pool = [s for s in pool if getattr(s, key) == value]
    if req.sample_ids:
        wanted = {sid for sid in req.sample_ids}
        pool = [s for s in pool if s.sample_id in wanted]
    return pool


async def _score_all(
    container: Container, samples: list[EvalSample]
) -> dict[str, JudgeScore]:
    sem = asyncio.Semaphore(max(1, container.settings.run_concurrency))

    async def _one(sample: EvalSample) -> JudgeScore:
        async with sem:
            return await container.judge.score(sample)

    results = await asyncio.gather(*(_one(s) for s in samples), return_exceptions=True)
    out: dict[str, JudgeScore] = {}
    errors: list[BaseException] = []
    for sample, result in zip(samples, results, strict=True):
        if isinstance(result, BaseException):
            errors.append(result)
        else:
            out[sample.sample_id] = result
    if errors and not out:
        raise errors[0]
    return out


def _summarise(
    *,
    container: Container,
    agent_version: str,
    picked: list[EvalSample],
    scores: dict[str, JudgeScore],
    failures: list[dict],
) -> EvalRunResult:
    settings = container.settings
    scored = [(s, scores[s.sample_id]) for s in picked if s.sample_id in scores]
    if not scored:
        raise InsufficientDataError("没有任何样本拿到 judge 分数，检查 agent / judge 连通性")

    pass_n = sum(1 for _s, sc in scored if sc.total >= settings.pass_threshold)
    mean = sum(sc.total for _s, sc in scored) / len(scored)

    by_bucket: dict[str, BucketSummary] = {}
    grouped: dict[str, list[tuple[EvalSample, JudgeScore]]] = defaultdict(list)
    for s, sc in scored:
        grouped[s.bucket].append((s, sc))
    for bucket in ("short", "medium", "long"):
        items = grouped.get(bucket)
        if not items:
            continue
        by_bucket[bucket] = BucketSummary(
            n=len(items),
            mean_score=round(sum(sc.total for _s, sc in items) / len(items), 2),
            pass_rate=round(
                sum(1 for _s, sc in items if sc.total >= settings.pass_threshold) / len(items), 4
            ),
            high_score_ratio=round(
                sum(1 for _s, sc in items if sc.total >= settings.high_score_threshold) / len(items), 4
            ),
        )

    buckets = {"0-59": 0, "60-79": 0, "80-100": 0}
    for _s, sc in scored:
        if sc.total < 60:
            buckets["0-59"] += 1
        elif sc.total < 80:
            buckets["60-79"] += 1
        else:
            buckets["80-100"] += 1
    distribution = {k: round(v / len(scored), 4) for k, v in buckets.items()}

    return EvalRunResult(
        agent_version=agent_version,
        judge_version=container.judge.judge_version,
        n=len(scored),
        pass_rate=round(pass_n / len(scored), 4),
        mean_score=round(mean, 2),
        by_bucket=by_bucket,
        score_distribution=distribution,
        trace_id=get_trace_id(),
        rubric_hash=container.rubric.rubric_hash,
        sample_ids=[s.sample_id for s, _ in scored],
        failures=len(failures),
        failure_details=failures,
    )


# ---------------- endpoints ----------------
@router.post("/run", response_model=EvalRunResult)
async def run_eval(
    req: EvalRunRequest, container: Container = Depends(get_container)
) -> EvalRunResult:
    settings = container.settings
    pool = _apply_filters(container.store.list_samples(), req)
    if not pool:
        raise InsufficientDataError("筛选后没有样本，检查 agent_version / filters / sample_ids")

    picked = (
        sorted(pool, key=lambda s: s.sample_id)
        if req.sample_ids
        else stratified_sample(
            pool,
            min_per_bucket=settings.min_per_bucket,
            hard_oversample_ratio=settings.hard_oversample_ratio,
            seed=settings.random_seed,
            max_total=req.sample_size or settings.default_sample_size,
        )
    )

    sem = asyncio.Semaphore(max(1, settings.run_concurrency))
    failures: list[dict] = []
    scored: list[tuple[EvalSample, JudgeScore]] = []

    async def _one(sample: EvalSample) -> None:
        async with sem:
            try:
                resp = await container.agent.invoke(sample)
                derived = sample.with_output(resp.output, sample.agent_version)
                score = await container.judge.score(derived)
                scored.append((derived, score))
            except Exception as exc:  # noqa: BLE001 - 单条失败不拖垮整批
                failures.append(
                    {"sample_id": sample.sample_id, "error": f"{type(exc).__name__}: {exc}"}
                )

    await asyncio.gather(*(_one(s) for s in picked))
    scores = {sc.sample_id: sc for _s, sc in scored}
    if scored:
        container.store.add_judge_scores([sc for _s, sc in scored])

    agent_version = req.agent_version or (picked[0].agent_version if picked else "unknown")
    result = _summarise(
        container=container,
        agent_version=agent_version,
        picked=[s for s, _ in scored],
        scores=scores,
        failures=failures,
    )
    container.audit.emit(
        "eval.run",
        agent_version=agent_version,
        judge_version=result.judge_version,
        n=result.n,
        pass_rate=result.pass_rate,
        failures=len(failures),
    )
    return result


@router.post("/calibrate", response_model=CalibrationReport)
async def calibrate(
    req: CalibrateRequest, container: Container = Depends(get_container)
) -> CalibrationReport:
    settings = container.settings
    judge_version = container.judge.judge_version
    if req.judge_version and req.judge_version != judge_version:
        raise HTTPException(
            400,
            f"当前加载的 judge 是 {judge_version}，无法为 {req.judge_version} 校准；"
            "换 judge 配置后重启，再跑校准。",
        )

    all_samples = container.store.list_samples()
    if not all_samples:
        raise InsufficientDataError("审计库里没有样本，先 seed 或导入数据集")

    picked = stratified_sample(
        all_samples,
        min_per_bucket=settings.min_per_bucket,
        hard_oversample_ratio=settings.hard_oversample_ratio,
        seed=settings.random_seed,
        max_total=req.n or settings.default_sample_size,
        buckets=req.buckets,
    )
    picked_ids = [s.sample_id for s in picked]

    existing = {
        sc.sample_id: sc for sc in container.store.list_judge_scores(judge_version=judge_version)
    }
    to_score = [s for s in picked if s.sample_id not in existing]
    new_scores = await _score_all(container, to_score) if to_score else {}
    if new_scores:
        container.store.add_judge_scores(list(new_scores.values()))
    all_scores = {**{sid: sc for sid, sc in existing.items() if sid in picked_ids}, **new_scores}
    if not all_scores:
        raise InsufficientDataError("本轮没有任何样本拿到 judge 分数")

    labels = [hl for hl in container.store.list_human_labels() if hl.sample_id in all_scores]
    if not labels:
        raise InsufficientDataError(
            "这些样本没有人工标注，无法计算 κ。先跑双盲标注（HumanLabel.blind=True）再校准"
        )

    pairs = load_probe_pairs(settings.data_dir)
    golden = load_golden_cases(settings.data_dir)
    findings = await container.bias_probe.run(
        samples=picked, judge_scores=all_scores, pairs=pairs, golden=golden
    )

    report = build_calibration_report(
        judge_version=judge_version,
        judge_scores=list(all_scores.values()),
        human_labels=labels,
        threshold=settings.pass_threshold,
        high_score_threshold=settings.high_score_threshold,
        samples=picked,
        bias_findings=findings,
        rubric_hash=container.rubric.rubric_hash,
        min_samples=settings.gate_min_samples,
        abstention_mode=req.abstention_mode or settings.calibration_abstention_mode,  # type: ignore[arg-type]
        band_edges=container.rubric.band_edges(),
        n_boot=settings.bootstrap_n,
        seed=settings.bootstrap_seed,
    )
    container.store.save_report(report)
    container.audit.emit(
        "eval.calibrate",
        judge_version=judge_version,
        n=report.n,
        kappa=report.judge_vs_human_kappa,
        kappa_ci=report.judge_vs_human_kappa_ci,
        qwk=report.ordinal.quadratic_weighted_kappa if report.ordinal else None,
        abstention_mode=report.abstention.mode if report.abstention else None,
        degenerate=report.degenerate_reasons,
        flagged_bias=findings.get("overall", {}).get("flagged", []),
    )
    return report


@router.get("/judge/status", response_model=JudgeStatus)
async def judge_status(
    judge_version: str | None = None, container: Container = Depends(get_container)
) -> JudgeStatus:
    settings = container.settings
    version = judge_version or container.judge.judge_version
    report = container.store.latest_report(judge_version)
    if report is None and judge_version is None:
        report = container.store.latest_report()

    if report is None:
        return JudgeStatus(
            judge_version=version,
            latest_kappa=None,
            passes_hard_gate=False,
            gate_tier=settings.gate_default_tier,  # type: ignore[arg-type]
            n=0,
            last_calibrated_at=None,
            recalibration_interval_days=settings.recalibration_interval_days,
            stale=True,
            notes=["还没有校准报告：先 POST /eval/calibrate"],
            rubric_hash=container.rubric.rubric_hash,
        )

    stale = True
    if report.created_at:
        try:
            created = datetime.fromisoformat(report.created_at.replace("Z", "+00:00"))
            if created.tzinfo is None:
                created = created.replace(tzinfo=timezone.utc)
            stale = (datetime.now(timezone.utc) - created).days >= max(
                1, settings.recalibration_interval_days
            )
        except ValueError:
            stale = True

    notes: list[str] = []
    if report.rubric_hash and report.rubric_hash != container.rubric.rubric_hash:
        notes.append("rubric 已变更：该报告对应的历史分数按规则失效")
    if report.judge_version != container.judge.judge_version:
        notes.append(f"报告版本 {report.judge_version} 与当前 judge {container.judge.judge_version} 不一致")
    if report.judge_vs_human_kappa is None:
        notes.append("κ 无定义（边际分布退化）：" + "；".join(report.degenerate_reasons or ["Pe=1"]))
    else:
        if report.human_ceiling_kappa is not None:
            gap = report.human_ceiling_kappa - report.judge_vs_human_kappa
            notes.append(f"judge κ 与人工天花板差 {gap:+.3f}")
        if report.judge_vs_human_kappa_ci:
            notes.append(
                f"κ 95% CI [{report.judge_vs_human_kappa_ci[0]:.3f}, "
                f"{report.judge_vs_human_kappa_ci[1]:.3f}]"
            )
    if report.ordinal and report.ordinal.quadratic_weighted_kappa is not None:
        notes.append(f"QWK（有序档位）={report.ordinal.quadratic_weighted_kappa:.3f}")
    if report.marginal and abs(report.marginal.drift) >= 0.15:
        notes.append(
            f"正例率漂移 {report.marginal.drift:+.2f}"
            f"（judge {report.marginal.judge_pos_rate:.2f} / 人工 {report.marginal.human_pos_rate:.2f}）"
        )
    degenerate_buckets = [b for b, st in report.by_length.items() if st.degenerate]
    if degenerate_buckets:
        notes.append(f"以下长度桶 κ 无定义（已置空而非报 1.0）：{degenerate_buckets}")

    passes_hard = bool(
        report.judge_vs_human_kappa is not None
        and report.judge_vs_human_kappa >= settings.gate_kappa_hard
        and report.n >= settings.gate_min_samples
        and not stale
        and len(report.labels) == 2
    )
    return JudgeStatus(
        judge_version=report.judge_version,
        latest_kappa=report.judge_vs_human_kappa,
        passes_hard_gate=passes_hard,
        gate_tier="hard_gate" if passes_hard else "soft_gate",
        n=report.n,
        last_calibrated_at=report.created_at or None,
        recalibration_interval_days=settings.recalibration_interval_days,
        stale=stale,
        notes=notes,
        rubric_hash=report.rubric_hash,
    )


@router.post("/gate/check", response_model=GateDecision)
async def gate_check(
    req: GateCheckRequest, container: Container = Depends(get_container)
) -> GateDecision:
    settings = container.settings
    tier = req.target_tier or settings.gate_default_tier
    if tier not in ("screening", "soft_gate", "hard_gate"):
        raise HTTPException(400, f"target_tier 只能是 screening / soft_gate / hard_gate，收到 {tier}")

    report = (
        container.store.latest_report(judge_version=req.judge_version)
        if req.judge_version
        else container.store.latest_report()
    )
    current_version = container.judge.judge_version
    upgraded = req.judge_upgraded or bool(report and report.judge_version != current_version)

    if report is None:
        decision = GateDecision(
            decision="needs_human",
            reason="尚无任何校准报告，judge 可信度未知；先跑 /eval/calibrate",
            required_kappa=settings.gate_threshold(tier),
            observed_kappa=0.0,
            gate_tier=tier,  # type: ignore[arg-type]
            recalibration_interval_days=settings.recalibration_interval_days,
            details={"candidate_version": req.candidate_version, "blocker": "no_report"},
        )
    elif len(report.labels) != 2:
        # 三分类报告的 κ 与二分类阈值不可比，不允许拿去判门禁
        decision = GateDecision(
            decision="needs_human",
            reason=(
                f"报告是 {len(report.labels)} 分类（{report.labels}），"
                "κ 与二分类门禁阈值不可比；用 exclude / recode_fail 模式重跑后再判"
            ),
            required_kappa=settings.gate_threshold(tier),
            observed_kappa=float(report.judge_vs_human_kappa or 0.0),
            gate_tier=tier,  # type: ignore[arg-type]
            recalibration_interval_days=settings.recalibration_interval_days,
            details={
                "candidate_version": req.candidate_version,
                "blocker": "three_class_report",
            },
        )
    elif report.judge_vs_human_kappa is None:
        decision = GateDecision(
            decision="needs_human",
            reason=(
                "κ 无定义（边际分布退化）：" + "；".join(report.degenerate_reasons or ["Pe=1"])
            ),
            required_kappa=settings.gate_threshold(tier),
            observed_kappa=0.0,
            gate_tier=tier,  # type: ignore[arg-type]
            recalibration_interval_days=settings.recalibration_interval_days,
            details={
                "candidate_version": req.candidate_version,
                "blocker": "kappa_undefined",
            },
        )
    else:
        decision = evaluate_gate(
            candidate_version=req.candidate_version,
            target_tier=tier,
            observed_kappa=report.judge_vs_human_kappa,
            n=report.n,
            settings=settings,
            last_calibrated_at=report.created_at or None,
            judge_upgraded=upgraded,
            kappa_ci=report.judge_vs_human_kappa_ci,
        )

    container.store.save_gate_decision(decision, req.candidate_version)
    container.audit.emit(
        "eval.gate",
        candidate_version=req.candidate_version,
        tier=tier,
        decision=decision.decision,
        observed_kappa=decision.observed_kappa,
    )
    return decision


@router.post("/judge/invalidate")
async def invalidate_judge(
    req: InvalidateRequest, container: Container = Depends(get_container)
) -> dict[str, object]:
    removed = container.store.invalidate_judge(req.judge_version)
    container.audit.emit(
        "judge.invalidate", judge_version=req.judge_version, removed=removed, reason=req.reason
    )
    return {
        "judge_version": req.judge_version,
        "invalidated_scores": removed,
        "note": "该版本分数已失效，历史报告保留但不可用于门禁；重跑 /eval/calibrate",
    }
