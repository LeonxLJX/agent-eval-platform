"""上线门禁：按用途分级阈值，把“judge 靠不靠得住”翻译成放行/拦截/需人工。

分级语义（明确写死，避免各处口径漂移）：
    screening（初筛）  : κ ≥ GATE_KAPPA_SCREENING -> needs_human（可进人工复核队列），否则 block
    soft_gate（非核心）: κ ≥ GATE_KAPPA_SOFT     -> pass；0.4≤κ<0.7 -> needs_human；否则 block
    hard_gate（核心发布）: 95% CI 下界 ≥ GATE_KAPPA_HARD -> pass；否则 block（不接受人工特批绕过）
前置条件（任一不满足即 needs_human，且不降级为 pass）：
    - 样本量 < GATE_MIN_SAMPLES        （κ 置信区间过宽）
    - 距上次校准 > RECALIBRATION_INTERVAL_DAYS
    - judge 模型 / rubric 升级          （历史分数失效，必须重校）
"""

from __future__ import annotations

from datetime import datetime, timezone

from app.core.config import Settings
from app.domain.report import GateDecision


def evaluate_gate(
    *,
    candidate_version: str,
    target_tier: str,
    observed_kappa: float,
    n: int,
    settings: Settings,
    last_calibrated_at: str | None = None,
    judge_upgraded: bool = False,
    kappa_ci: list[float] | None = None,
    now: datetime | None = None,
) -> GateDecision:
    required = settings.gate_threshold(target_tier)
    now = now or datetime.now(timezone.utc)
    ci_lower = kappa_ci[0] if kappa_ci else None
    details: dict[str, object] = {
        "candidate_version": candidate_version,
        "n": n,
        "min_samples": settings.gate_min_samples,
        "last_calibrated_at": last_calibrated_at,
        "kappa_ci": kappa_ci,
        "kappa_ci_lower": ci_lower,
    }

    stale = False
    if last_calibrated_at:
        try:
            last = datetime.fromisoformat(last_calibrated_at.replace("Z", "+00:00"))
            if last.tzinfo is None:
                last = last.replace(tzinfo=timezone.utc)
            stale = (now - last).days >= max(1, settings.recalibration_interval_days)
        except ValueError:
            stale = True
    details["stale"] = stale

    if judge_upgraded:
        return GateDecision(
            decision="needs_human",
            reason="judge 模型或 rubric 已升级，历史分数按设计失效，必须重跑 /eval/calibrate 后再判门禁",
            required_kappa=required,
            observed_kappa=observed_kappa,
            gate_tier=target_tier,  # type: ignore[arg-type]
            recalibration_interval_days=settings.recalibration_interval_days,
            details={**details, "blocker": "judge_upgraded"},
        )

    if n < settings.gate_min_samples:
        return GateDecision(
            decision="needs_human",
            reason=f"校准样本 {n} < 最小要求 {settings.gate_min_samples}，κ 不可信，需补样本",
            required_kappa=required,
            observed_kappa=observed_kappa,
            gate_tier=target_tier,  # type: ignore[arg-type]
            recalibration_interval_days=settings.recalibration_interval_days,
            details={**details, "blocker": "insufficient_samples"},
        )

    if stale:
        return GateDecision(
            decision="needs_human",
            reason=(
                f"距上次校准超过 {settings.recalibration_interval_days} 天，"
                "需先重跑 /eval/calibrate"
            ),
            required_kappa=required,
            observed_kappa=observed_kappa,
            gate_tier=target_tier,  # type: ignore[arg-type]
            recalibration_interval_days=settings.recalibration_interval_days,
            details={**details, "blocker": "stale_calibration"},
        )

    if target_tier == "screening":
        if observed_kappa >= required:
            return GateDecision(
                decision="needs_human",
                reason=(
                    f"初筛通过（κ={observed_kappa:.3f} ≥ {required}），"
                    "按分级规则初筛永不自动放行，需人工复核后进入软门禁"
                ),
                required_kappa=required,
                observed_kappa=observed_kappa,
                gate_tier="screening",
                recalibration_interval_days=settings.recalibration_interval_days,
                details={**details, "screening_passed": True},
            )
        return GateDecision(
            decision="block",
            reason=f"初筛未达标（κ={observed_kappa:.3f} < {required}），先修 rubric 锚点与数据",
            required_kappa=required,
            observed_kappa=observed_kappa,
            gate_tier="screening",
            recalibration_interval_days=settings.recalibration_interval_days,
            details={**details, "screening_passed": False},
        )

    if target_tier == "soft_gate":
        if observed_kappa >= required:
            return GateDecision(
                decision="pass",
                reason=f"非核心场景放行（κ={observed_kappa:.3f} ≥ {required}）",
                required_kappa=required,
                observed_kappa=observed_kappa,
                gate_tier="soft_gate",
                recalibration_interval_days=settings.recalibration_interval_days,
                details=details,
            )
        if observed_kappa >= settings.gate_kappa_screening:
            return GateDecision(
                decision="needs_human",
                reason=(
                    f"κ={observed_kappa:.3f} 落在 [{settings.gate_kappa_screening}, {required}) "
                    "灰区，不能自动放行，可人工决策（记录在案）"
                ),
                required_kappa=required,
                observed_kappa=observed_kappa,
                gate_tier="soft_gate",
                recalibration_interval_days=settings.recalibration_interval_days,
                details={**details, "in_grey_zone": True},
            )
        return GateDecision(
            decision="block",
            reason=f"κ={observed_kappa:.3f} < {settings.gate_kappa_screening}，judge 不可信",
            required_kappa=required,
            observed_kappa=observed_kappa,
            gate_tier="soft_gate",
            recalibration_interval_days=settings.recalibration_interval_days,
            details=details,
        )

    # hard_gate：用 95% CI 下界而不是点估计。
    # 点估计会因为一次抽样抖动把 0.78 报成 0.82，"刚好过线"这种事在资金链路上
    # 不该由运气决定；区间下界过不了线，就当作没过。
    if ci_lower is None:
        return GateDecision(
            decision="needs_human",
            reason=(
                f"κ={observed_kappa:.3f} 但缺 95% CI：核心发布不接受无区间的点估计，"
                "先跑 cluster bootstrap 再判"
            ),
            required_kappa=required,
            observed_kappa=observed_kappa,
            gate_tier="hard_gate",
            recalibration_interval_days=settings.recalibration_interval_days,
            details={**details, "blocker": "missing_ci"},
        )
    if ci_lower >= required:
        return GateDecision(
            decision="pass",
            reason=(
                f"核心发布放行（κ={observed_kappa:.3f}，95% CI 下界 {ci_lower:.3f} ≥ {required}）："
                "区间下界都过线，才算稳定过线"
            ),
            required_kappa=required,
            observed_kappa=observed_kappa,
            gate_tier="hard_gate",
            recalibration_interval_days=settings.recalibration_interval_days,
            details={**details, "effective_lower_bound": ci_lower},
        )
    return GateDecision(
        decision="block",
        reason=(
            f"核心发布拦截（κ={observed_kappa:.3f} 点估计过线，但 95% CI 下界 "
            f"{ci_lower:.3f} < {required}）：样本量不足以证明稳定过线，不允许人工特批绕过"
        ),
        required_kappa=required,
        observed_kappa=observed_kappa,
        gate_tier="hard_gate",
        recalibration_interval_days=settings.recalibration_interval_days,
        details={**details, "effective_lower_bound": ci_lower},
    )
