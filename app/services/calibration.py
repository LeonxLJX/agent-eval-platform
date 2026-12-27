"""Judge 校准核心指标。

实现清单（每条都能手算复核，且都允许"无定义"而不是硬凑一个数）：
    κ        = (Po - Pe) / (1 - Pe)
    QWK      = 1 - Σ w_ij·O_ij / Σ w_ij·E_ij，w_ij = (i-j)^2/(k-1)^2   （有序分档）
    φ        = (n11·n00 - n10·n01) / sqrt(…)                           （边际漂移方向）
    CI       = cluster bootstrap（按 (bucket, difficulty, agent_version) 重采样层级单位）

「无定义」的三种来源，一律输出 null + reason，不输出 1.0：
    - Pe = 1（双方边际分布退化，κ 的 0/0）
    - 分层桶里只有单一标签
    - 可比较样本不足
"""

from __future__ import annotations

import math
from collections import Counter, defaultdict
from collections.abc import Callable, Sequence
from datetime import datetime, timezone

import numpy as np

from app.domain.report import (
    AbstentionMode,
    AbstentionStats,
    BINARY_LABELS,
    CalibrationReport,
    ClassMetrics,
    LengthBucketStats,
    MarginalStats,
    OrdinalStats,
    THREE_LABELS,
)
from app.domain.sample import BUCKET_ORDER, EvalSample
from app.domain.score import HumanLabel, JudgeScore

DEFAULT_BAND_EDGES: tuple[float, ...] = (0.0, 30.0, 55.0, 75.0, 90.0)

arrays = tuple[Sequence[str], Sequence[str]]


# ---------------------------------------------------------------- 基础指标
def _arrays(a: Sequence[str], b: Sequence[str]) -> tuple[np.ndarray, np.ndarray]:
    if len(a) != len(b):
        raise ValueError(f"label arrays length mismatch: {len(a)} vs {len(b)}")
    return np.asarray(list(a), dtype=object), np.asarray(list(b), dtype=object)


def observed_agreement(a: Sequence[str], b: Sequence[str]) -> float:
    if not a:
        raise ValueError("empty label sequences")
    x, y = _arrays(a, b)
    return float(np.mean(x == y))


def expected_agreement(a: Sequence[str], b: Sequence[str]) -> float:
    if not a:
        raise ValueError("empty label sequences")
    ca, cb = Counter(a), Counter(b)
    n = len(a)
    return float(sum((ca[k] / n) * (cb[k] / n) for k in set(ca) | set(cb)))


def cohen_kappa(a: Sequence[str], b: Sequence[str]) -> float | None:
    """Cohen's κ；Pe == 1 时返回 None（0/0 无定义），绝不返回 1.0 假装完美。"""
    po = observed_agreement(a, b)
    pe = expected_agreement(a, b)
    if abs(1.0 - pe) < 1e-12:
        return None
    return (po - pe) / (1.0 - pe)


def cohen_kappa_with_pe(a: Sequence[str], b: Sequence[str]) -> tuple[float | None, float, float]:
    po = observed_agreement(a, b)
    pe = expected_agreement(a, b)
    if abs(1.0 - pe) < 1e-12:
        return None, po, pe
    return (po - pe) / (1.0 - pe), po, pe


def weighted_kappa(
    a: Sequence[int], b: Sequence[int], n_categories: int, weights: str = "quadratic"
) -> float | None:
    """有序/加权 κ。a、b 是 0..n_categories-1 的档位编码。"""
    if len(a) != len(b) or not a:
        raise ValueError("ordinal code arrays must be non-empty and equal length")
    k = n_categories
    if k < 2:
        return None
    mat = np.zeros((k, k), dtype=float)
    for i, j in zip(a, b, strict=True):
        mat[int(i), int(j)] += 1.0
    total = mat.sum()
    if total == 0:
        return None
    row = mat.sum(axis=1)
    col = mat.sum(axis=0)
    expected = np.outer(row, col) / total
    if weights == "quadratic":
        w = np.array([[(i - j) ** 2 / ((k - 1) ** 2) for j in range(k)] for i in range(k)])
    elif weights == "linear":
        w = np.array([[abs(i - j) / (k - 1) for j in range(k)] for i in range(k)])
    else:
        raise ValueError(f"unsupported weights: {weights}")
    observed_disagreement = float((w * mat).sum())
    expected_disagreement = float((w * expected).sum())
    if expected_disagreement <= 1e-12:
        return None
    return 1.0 - observed_disagreement / expected_disagreement


def band_codes(totals: Sequence[float], edges: Sequence[float]) -> list[int]:
    edges = list(edges)
    codes: list[int] = []
    for t in totals:
        code = 0
        for i, edge in enumerate(edges):
            if t >= edge:
                code = i
        codes.append(min(code, len(edges) - 1))
    return codes


def phi_coefficient(a: Sequence[str], b: Sequence[str], labels: Sequence[str] = BINARY_LABELS) -> float | None:
    """二分类 φ 系数。κ 与 φ 的差 = judge 正例率相对人工漂移了多少。"""
    if len(labels) != 2:
        return None
    if not a or len(a) != len(b):
        return None
    pos = labels[0]
    n11 = sum(1 for x, y in zip(a, b, strict=True) if x == pos and y == pos)
    n10 = sum(1 for x, y in zip(a, b, strict=True) if x == pos and y != pos)
    n01 = sum(1 for x, y in zip(a, b, strict=True) if x != pos and y == pos)
    n00 = sum(1 for x, y in zip(a, b, strict=True) if x != pos and y != pos)
    denominator = math.sqrt((n11 + n10) * (n01 + n00) * (n11 + n01) * (n10 + n00))
    if denominator == 0 or n11 + n10 + n01 + n00 == 0:
        return None
    return (n11 * n00 - n10 * n01) / denominator


def confusion_matrix(
    y_true: Sequence[str], y_pred: Sequence[str], labels: Sequence[str] = BINARY_LABELS
) -> list[list[int]]:
    """行 = 人工（真值），列 = judge。"""
    idx = {lab: i for i, lab in enumerate(labels)}
    mat = [[0] * len(labels) for _ in labels]
    for t, p in zip(y_true, y_pred, strict=True):
        mat[idx[t]][idx[p]] += 1
    return mat


def per_class_metrics(
    y_true: Sequence[str], y_pred: Sequence[str], labels: Sequence[str] = BINARY_LABELS
) -> dict[str, ClassMetrics]:
    out: dict[str, ClassMetrics] = {}
    for lab in labels:
        tp = sum(1 for t, p in zip(y_true, y_pred, strict=True) if t == lab and p == lab)
        fp = sum(1 for t, p in zip(y_true, y_pred, strict=True) if t != lab and p == lab)
        fn = sum(1 for t, p in zip(y_true, y_pred, strict=True) if t == lab and p != lab)
        precision = tp / (tp + fp) if (tp + fp) else 0.0
        recall = tp / (tp + fn) if (tp + fn) else 0.0
        f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0
        out[lab] = ClassMetrics(
            precision=round(precision, 4), recall=round(recall, 4), f1=round(f1, 4)
        )
    return out


def consensus_label(labels: Sequence[str]) -> str:
    """多数票；平票时取第一位标注员的结论（rater 顺序固定，保证可复现）。"""
    if not labels:
        raise ValueError("no labels to aggregate")
    counts = Counter(labels).most_common()
    if len(counts) > 1 and counts[0][1] == counts[1][1]:
        return labels[0]
    return counts[0][0]


# ---------------------------------------------------------------- 置信区间
def cluster_bootstrap_ci(
    clusters: Sequence[str],
    statistic: Callable[[np.ndarray], float | None],
    *,
    n_boot: int = 2000,
    seed: int = 42,
    alpha: float = 0.05,
) -> list[float] | None:
    """聚类 bootstrap。

    样本是按 (bucket, difficulty, agent_version) 分层抽的，同一层内样本相关，
    朴素 bootstrap 会把方差估小。这里按"层"整体重采样（resample the stratum,
    not the row），与设计一致。
    """
    if len(clusters) == 0:
        return None
    rng = np.random.default_rng(seed)
    groups: dict[str, list[int]] = defaultdict(list)
    for i, c in enumerate(clusters):
        groups[c].append(i)
    keys = list(groups)
    if len(keys) < 2:
        return None

    values: list[float] = []
    for _ in range(n_boot):
        picked = rng.integers(0, len(keys), size=len(keys))
        idx: list[int] = []
        for p in picked:
            idx.extend(groups[keys[int(p)]])
        if not idx:
            continue
        stat = statistic(np.asarray(idx))
        if stat is None or not math.isfinite(stat):
            continue
        values.append(float(stat))
    if len(values) < max(50, n_boot // 10):
        return None
    lo, hi = np.percentile(values, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return [round(float(lo), 4), round(float(hi), 4)]


# ---------------------------------------------------------------- 主流程
def _recommendation(
    judge_kappa: float | None,
    ceiling: float | None,
    n: int,
    min_n: int,
    marginal: MarginalStats | None,
    ordinal: OrdinalStats | None,
    ci: list[float] | None,
) -> str:
    if n < min_n:
        return f"样本量 {n} < 建议最小 {min_n}，κ 的置信区间过宽，先补样本再谈门禁。"

    parts: list[str] = []
    if judge_kappa is None:
        parts.append("二分类 κ 无定义（边际分布退化），本次无法作为门禁依据。")
    elif ceiling is None:
        parts.append("人工天花板 κ 不可用（标注员重叠样本不足或退化），一致性缺少参照。")
    else:
        gap = ceiling - judge_kappa
        if judge_kappa > ceiling + 0.02:
            parts.append(
                "judge κ 高于人工天花板：天花板被标注噪声（抖动 + 诚实分歧）压低，"
                "说明 judge 与共识一致得比两个标注员彼此更稳；这不是 judge 更聪明，"
                "而是它确定性强。此时天花板只能当参照，不能当上限。"
            )
        elif gap <= 0.02:
            parts.append("judge 已逼近人工天花板，可作为自动门禁依据；继续监控漂移。")
        elif gap <= 0.1:
            parts.append(f"judge 距人工天花板差 {gap:.3f}，可用于初筛，核心发布仍需人工抽检。")
        else:
            parts.append(f"judge 距人工天花板差 {gap:.3f}：先改 rubric 锚点与一票否决，再谈门禁。")

    if ci:
        parts.append(f"95% CI [{ci[0]:.3f}, {ci[1]:.3f}]，判断门禁是否卡在阈值边缘要用区间而不是点估计。")

    if marginal and abs(marginal.drift) >= 0.15:
        side = "偏严" if marginal.drift < 0 else "偏松"
        parts.append(
            f"judge 正例率 {marginal.judge_pos_rate:.2f} vs 人工 {marginal.human_pos_rate:.2f}，"
            f"基准整体{side}（漂移 {marginal.drift:+.2f}，φ={marginal.phi}）：先校基准，别先改 rubric。"
        )

    if ordinal and ordinal.quadratic_weighted_kappa is not None and judge_kappa is not None:
        gap_ord = ordinal.quadratic_weighted_kappa - judge_kappa
        if gap_ord > 0.15:
            parts.append(
                f"QWK={ordinal.quadratic_weighted_kappa:.3f} 明显高于二分类 κ，"
                "说明多数分歧是「差半档」而不是「判反」，二分类阈值可能切得太硬。"
            )
    return " ".join(parts)


def build_calibration_report(
    *,
    judge_version: str,
    judge_scores: Sequence[JudgeScore],
    human_labels: Sequence[HumanLabel],
    threshold: float = 60.0,
    high_score_threshold: float = 80.0,
    samples: Sequence[EvalSample] | None = None,
    bias_findings: dict | None = None,
    rubric_hash: str = "",
    min_samples: int = 30,
    abstention_mode: AbstentionMode = "exclude",
    band_edges: Sequence[float] = DEFAULT_BAND_EDGES,
    n_boot: int = 2000,
    seed: int = 42,
    min_cluster_size: int = 2,
) -> CalibrationReport:
    band_edges = list(band_edges)
    labels_list: list[str] = (
        list(THREE_LABELS) if abstention_mode == "three_class" else list(BINARY_LABELS)
    )
    judge_map = {s.sample_id: s for s in judge_scores}
    by_rater: dict[str, dict[str, HumanLabel]] = defaultdict(dict)
    for hl in human_labels:
        by_rater[hl.rater_id][hl.sample_id] = hl
    raters = sorted(by_rater)
    if not raters:
        raise ValueError("no human labels: 无法校准 judge")

    degenerate: list[str] = []
    n_abstained = sum(1 for s in judge_map.values() if s.abstained)

    # ---- 弃权处理 ----
    usable: dict[str, JudgeScore] = {}
    for sid, sc in judge_map.items():
        if sc.abstained and abstention_mode == "exclude":
            continue
        usable[sid] = sc

    # ---- 逐样本标签 ----
    units_sample_ids: list[str] = []
    human_labels_seq: list[str] = []
    judge_labels_seq: list[str] = []
    for sid in sorted(usable):
        if not all(sid in by_rater[r] for r in raters):
            continue
        consensus = consensus_label([by_rater[r][sid].label for r in raters])
        if consensus == "cannot_assess" and abstention_mode != "three_class":
            # 人工弃权在二分类模式下没有对应类别，剔除并计入退化说明
            continue
        judge_label = usable[sid].as_label(
            threshold, recode_abstain_as_fail=(abstention_mode == "recode_fail")
        )
        if judge_label == "cannot_assess" and abstention_mode != "three_class":
            continue
        units_sample_ids.append(sid)
        human_labels_seq.append(consensus)
        judge_labels_seq.append(judge_label)

    if not units_sample_ids:
        raise ValueError("judge 分数与人工标注没有可比交集（或全部弃权）")

    n_used = len(units_sample_ids)
    sample_map = {s.sample_id: s for s in (samples or [])}

    def _cluster_of(sid: str) -> str:
        s = sample_map.get(sid)
        if s is None:
            return "unknown"
        return f"{s.bucket}|{s.difficulty}|{s.agent_version}"

    clusters = [_cluster_of(sid) for sid in units_sample_ids]

    # ---- 主指标 ----
    kappa, po, pe = cohen_kappa_with_pe(human_labels_seq, judge_labels_seq)
    if kappa is None:
        degenerate.append("overall: Pe=1（双方边际分布退化，κ 无定义）")
    ci = cluster_bootstrap_ci(
        clusters,
        lambda idx: cohen_kappa(
            [human_labels_seq[i] for i in idx], [judge_labels_seq[i] for i in idx]
        ),
        n_boot=n_boot,
        seed=seed,
    )

    # ---- 人工天花板 ----
    ceiling: float | None = None
    ceiling_ci: list[float] | None = None
    if len(raters) >= 2:
        r1, r2 = by_rater[raters[0]], by_rater[raters[1]]
        overlap = sorted(set(r1) & set(r2))
        if len(overlap) >= max(2, min_cluster_size):
            ceiling = cohen_kappa([r1[i].label for i in overlap], [r2[i].label for i in overlap])
            if ceiling is None:
                degenerate.append("human_ceiling: 标注员边际分布退化，天花板无定义")
            ceiling_ci = cluster_bootstrap_ci(
                [_cluster_of(i) for i in overlap],
                lambda idx: cohen_kappa(
                    [r1[overlap[i]].label for i in idx], [r2[overlap[i]].label for i in idx]
                ),
                n_boot=n_boot,
                seed=seed + 1,
            )

    # ---- 边际分布 + φ ----
    marginal: MarginalStats | None = None
    if len(labels_list) == 2:
        n_pass_judge = sum(1 for x in judge_labels_seq if x == "pass")
        n_pass_human = sum(1 for x in human_labels_seq if x == "pass")
        marginal = MarginalStats(
            judge_pos_rate=round(n_pass_judge / n_used, 4),
            human_pos_rate=round(n_pass_human / n_used, 4),
            drift=round((n_pass_judge - n_pass_human) / n_used, 4),
            phi=None
            if (p := phi_coefficient(human_labels_seq, judge_labels_seq)) is None
            else round(p, 4),
            observed_agreement=round(po, 4),
            expected_agreement=round(pe, 4),
            n=n_used,
        )

    # ---- 有序一致性（QWK，按 rubric 档位分档）----
    human_totals: list[float] = []
    judge_totals: list[float] = []
    ordinal_ids: list[str] = []
    for sid in units_sample_ids:
        totals = [by_rater[r][sid].total for r in raters]
        human_totals.append(sum(totals) / len(totals))
        judge_totals.append(usable[sid].total)
        ordinal_ids.append(sid)

    ordinal: OrdinalStats | None = None
    n_bands = len(band_edges)
    if n_bands >= 2:
        h_codes = band_codes(human_totals, band_edges)
        j_codes = band_codes(judge_totals, band_edges)
        qwk = weighted_kappa(h_codes, j_codes, n_bands)
        qwk_degenerate = qwk is None
        if qwk_degenerate:
            degenerate.append("ordinal: 分档后期望不一致为 0，QWK 无定义")
        ordinal_ci = cluster_bootstrap_ci(
            clusters,
            lambda idx: weighted_kappa(
                [h_codes[i] for i in idx], [j_codes[i] for i in idx], n_bands
            ),
            n_boot=n_boot,
            seed=seed + 2,
        )
        band_counts = Counter(h_codes)
        if len(band_counts) == 1 and n_used >= 3:
            degenerate.append(
                f"ordinal: 人工标注全部落在同一档（{band_counts.most_common(1)[0][0]}），QWK 不可信"
            )
        ordinal = OrdinalStats(
            quadratic_weighted_kappa=None if qwk is None else round(qwk, 4),
            band_edges=band_edges,
            n_bands=n_bands,
            n=n_used,
            degenerate=qwk_degenerate,
            kappa_ci=ordinal_ci,
        )

    # ---- 混淆矩阵 / per-class / 通过率 ----
    cls_metrics = per_class_metrics(human_labels_seq, judge_labels_seq, labels_list)
    cm = confusion_matrix(human_labels_seq, judge_labels_seq, labels_list)
    binary_idx = [i for i, lab in enumerate(judge_labels_seq) if lab in ("pass", "fail")]
    pass_rate = (
        sum(1 for i in binary_idx if judge_labels_seq[i] == "pass") / len(binary_idx)
        if binary_idx
        else 0.0
    )

    # ---- 分桶 ----
    buckets: dict[str, list[int]] = defaultdict(list)
    for i, sid in enumerate(units_sample_ids):
        s = sample_map.get(sid)
        buckets[s.bucket if s else "unknown"].append(i)

    by_length: dict[str, LengthBucketStats] = {}
    ordered_buckets = [b for b in BUCKET_ORDER if b in buckets] + sorted(
        set(buckets) - set(BUCKET_ORDER)
    )
    for bucket in ordered_buckets:
        idx = buckets[bucket]
        h = [human_labels_seq[i] for i in idx]
        j = [judge_labels_seq[i] for i in idx]
        kappa_b = cohen_kappa(h, j) if len(idx) >= 2 else None
        single_class = len(set(h) | set(j)) == 1
        reason: str | None = None
        if kappa_b is None:
            reason = (
                "degenerate_marginal: 该桶内人工与 judge 只有单一标签，κ 无定义"
                if single_class
                else "degenerate_marginal: Pe=1"
            )
        high = sum(1 for i in idx if usable[units_sample_ids[i]].total >= high_score_threshold) / len(idx)
        by_length[bucket] = LengthBucketStats(
            kappa=None if kappa_b is None else round(kappa_b, 4),
            n=len(idx),
            high_score_ratio=round(high, 4),
            degenerate=kappa_b is None,
            reason=reason,
        )
        if kappa_b is None:
            degenerate.append(f"by_length.{bucket}: {reason}")

    abstention = AbstentionStats(
        mode=abstention_mode,
        n_abstained=n_abstained,
        coverage=round(n_used / max(1, len(judge_map)), 4),
        n_used=n_used,
        three_class_kappa=(round(kappa, 4) if (abstention_mode == "three_class" and kappa is not None) else None),
    )

    return CalibrationReport(
        judge_version=judge_version,
        n=n_used,
        human_ceiling_kappa=None if ceiling is None else round(ceiling, 4),
        judge_vs_human_kappa=None if kappa is None else round(kappa, 4),
        agreement_rate=round(po, 4),
        per_class=cls_metrics,
        confusion_matrix=cm,
        by_length=by_length,
        bias_findings=bias_findings or {},
        pass_at_threshold=round(pass_rate, 4),
        threshold=threshold,
        rubric_hash=rubric_hash,
        created_at=datetime.now(timezone.utc).isoformat(),
        recommendation=_recommendation(kappa, ceiling, n_used, min_samples, marginal, ordinal, ci),
        labels=labels_list,
        judge_vs_human_kappa_ci=ci,
        human_ceiling_kappa_ci=ceiling_ci,
        marginal=marginal,
        ordinal=ordinal,
        abstention=abstention,
        ci_method="cluster bootstrap（重采样单位 = bucket|difficulty|agent_version，百分位法 95%）",
        degenerate_reasons=degenerate,
    )
