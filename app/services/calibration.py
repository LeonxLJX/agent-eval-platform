"""Judge 校准核心指标：Cohen's κ、混淆矩阵、per-class P/R/F1、分桶一致性。

所有实现的公式都能手算复核：
    κ = (Po - Pe) / (1 - Pe)
    Po = 一致率 = 对角线和 / 总数
    Pe = Σ_c (该类在两边的边际频率乘积)
"""

from __future__ import annotations

from collections import Counter, defaultdict
from collections.abc import Sequence
from datetime import datetime, timezone

import numpy as np

from app.domain.report import CalibrationReport, ClassMetrics, LengthBucketStats
from app.domain.sample import BUCKET_ORDER, EvalSample
from app.domain.score import HumanLabel, JudgeScore

LABELS: tuple[str, ...] = ("pass", "fail")


class KappaUndefinedError(ValueError):
    """Pe == 1（两边都只出现同一类）时 κ 无定义，显式区分于“算出来是 0”。"""

    def __init__(self, po: float) -> None:
        super().__init__(f"kappa undefined: Pe=1 (Po={po})")
        self.po = po


def _as_label_arrays(a: Sequence[str], b: Sequence[str]) -> tuple[np.ndarray, np.ndarray]:
    if len(a) != len(b):
        raise ValueError(f"label arrays length mismatch: {len(a)} vs {len(b)}")
    return np.asarray(list(a), dtype=object), np.asarray(list(b), dtype=object)


def observed_agreement(a: Sequence[str], b: Sequence[str]) -> float:
    if not a:
        raise ValueError("empty label sequences")
    x, y = _as_label_arrays(a, b)
    return float(np.mean(x == y))


def expected_agreement(a: Sequence[str], b: Sequence[str]) -> float:
    if not a:
        raise ValueError("empty label sequences")
    ca, cb = Counter(a), Counter(b)
    n = len(a)
    return float(sum((ca[k] / n) * (cb[k] / n) for k in set(ca) | set(cb)))


def cohen_kappa(a: Sequence[str], b: Sequence[str]) -> float:
    """Cohen's κ。Pe == 1 时按惯例：完全一致取 1.0，否则取 0.0。"""
    po = observed_agreement(a, b)
    pe = expected_agreement(a, b)
    if abs(1.0 - pe) < 1e-12:
        return 1.0 if abs(po - 1.0) < 1e-12 else 0.0
    return (po - pe) / (1.0 - pe)


def confusion_matrix(
    y_true: Sequence[str], y_pred: Sequence[str], labels: Sequence[str] = LABELS
) -> list[list[int]]:
    """行 = 人工（真值），列 = judge。"""
    idx = {lab: i for i, lab in enumerate(labels)}
    mat = [[0] * len(labels) for _ in labels]
    for t, p in zip(y_true, y_pred, strict=True):
        mat[idx[t]][idx[p]] += 1
    return mat


def per_class_metrics(
    y_true: Sequence[str], y_pred: Sequence[str], labels: Sequence[str] = LABELS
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


def _recommendation(judge_kappa: float, ceiling: float, n: int, min_n: int) -> str:
    if n < min_n:
        return f"样本量 {n} < 建议最小 {min_n}，κ 的置信区间过宽，先补样本再谈门禁。"
    gap = ceiling - judge_kappa
    if gap <= 0.02:
        return "judge 已逼近人工天花板，可作为自动门禁依据；继续监控漂移。"
    if gap <= 0.1:
        return f"judge 距人工天花板差 {gap:.3f}，可用于初筛，核心发布仍需人工抽检。"
    return f"judge 距人工天花板差 {gap:.3f}，先改 rubric 锚点与一票否决，再谈门禁。"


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
    expected_n: Sequence[str] | None = None,
) -> CalibrationReport:
    judge_map = {s.sample_id: s for s in judge_scores}

    by_rater: dict[str, dict[str, HumanLabel]] = defaultdict(dict)
    for hl in human_labels:
        by_rater[hl.rater_id][hl.sample_id] = hl
    raters = sorted(by_rater)
    if not raters:
        raise ValueError("no human labels: 无法校准 judge")

    # 1) 人工天花板：两名标注员之间的 κ
    ceiling = 1.0
    if len(raters) >= 2:
        r1, r2 = by_rater[raters[0]], by_rater[raters[1]]
        ids = sorted(set(r1) & set(r2))
        if len(ids) < 2:
            raise ValueError("两名标注员的重叠样本不足 2 条，无法计算天花板 κ")
        ceiling = cohen_kappa([r1[i].label for i in ids], [r2[i].label for i in ids])

    # 2) 人工共识标签 vs judge 标签
    ids = sorted(
        {sid for sid in judge_map if all(sid in by_rater[r] for r in raters)}
    )
    if not ids:
        raise ValueError("judge 分数与人工标注没有交集样本")
    human_consensus = [consensus_label([by_rater[r][sid].label for r in raters]) for sid in ids]
    judge_scores_seq = [judge_map[sid] for sid in ids]
    judge_labels = [s.as_label(threshold) for s in judge_scores_seq]

    judge_kappa = cohen_kappa(human_consensus, judge_labels)
    agreement = observed_agreement(human_consensus, judge_labels)
    cls_metrics = per_class_metrics(human_consensus, judge_labels)
    cm = confusion_matrix(human_consensus, judge_labels)
    pass_rate = sum(1 for lab in judge_labels if lab == "pass") / len(ids)

    # 3) 分桶一致性 + 高分占比
    sample_map = {s.sample_id: s for s in (samples or [])}
    buckets: dict[str, list[str]] = defaultdict(list)
    for sid in ids:
        s = sample_map.get(sid)
        buckets[s.bucket if s else "unknown"].append(sid)

    by_length: dict[str, LengthBucketStats] = {}
    ordered_buckets = [b for b in BUCKET_ORDER if b in buckets] + sorted(
        set(buckets) - set(BUCKET_ORDER)
    )
    for bucket in ordered_buckets:
        bid = buckets[bucket]
        human_b = [consensus_label([by_rater[r][sid].label for r in raters]) for sid in bid]
        judge_b = [judge_map[sid].as_label(threshold) for sid in bid]
        kappa_b = cohen_kappa(human_b, judge_b) if len(bid) >= 2 else 0.0
        high = sum(1 for sid in bid if judge_map[sid].total >= high_score_threshold) / len(bid)
        by_length[bucket] = LengthBucketStats(
            kappa=round(kappa_b, 4), n=len(bid), high_score_ratio=round(high, 4)
        )

    return CalibrationReport(
        judge_version=judge_version,
        n=len(ids),
        human_ceiling_kappa=round(ceiling, 4),
        judge_vs_human_kappa=round(judge_kappa, 4),
        agreement_rate=round(agreement, 4),
        per_class=cls_metrics,
        confusion_matrix=cm,
        by_length=by_length,
        bias_findings=bias_findings or {},
        pass_at_threshold=round(pass_rate, 4),
        threshold=threshold,
        rubric_hash=rubric_hash,
        created_at=datetime.now(timezone.utc).isoformat(),
        recommendation=_recommendation(judge_kappa, ceiling, len(ids), min_samples),
    )
