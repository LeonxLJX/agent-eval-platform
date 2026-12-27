"""报告与门禁决策模型。字段名即对外契约（v0.2 起补齐统计口径披露）。

v0.2 的三处契约变化，全部是"把话说全"而不是"改结论"：
1. `by_length[*].kappa` 允许为 null —— 退化边际分布下 κ 无定义，不允许再报 1.0；
2. 新增 `marginal` / `ordinal` / `abstention` 三个披露块（边际分布、有序一致性、弃权处理）；
3. 所有 κ 带 cluster bootstrap 95% CI（`ci_method` 写清重采样单位）。
"""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

Decision = Literal["pass", "block", "needs_human"]
Tier = Literal["screening", "soft_gate", "hard_gate"]
AbstentionMode = Literal["exclude", "recode_fail", "three_class"]

BINARY_LABELS: tuple[str, ...] = ("pass", "fail")
THREE_LABELS: tuple[str, ...] = ("pass", "fail", "cannot_assess")


class ClassMetrics(BaseModel):
    precision: float
    recall: float
    f1: float


class LengthBucketStats(BaseModel):
    kappa: float | None
    n: int
    high_score_ratio: float
    degenerate: bool = False
    reason: str | None = None


class MarginalStats(BaseModel):
    """边际分布披露：judge 与人工的正例比例差了多少。

    这是"κ 低"最常见的真因：判定基准整体偏移（marginal / base-rate drift），
    而不是随机噪声。φ 系数专门量化这个偏移方向。
    """

    judge_pos_rate: float
    human_pos_rate: float
    drift: float                     # judge_pos_rate - human_pos_rate
    phi: float | None                # φ 系数（二分类相关）
    observed_agreement: float        # Po
    expected_agreement: float        # Pe
    n: int


class OrdinalStats(BaseModel):
    """有序一致性：同一批分数按 rubric 档位分档后算 quadratic weighted κ。

    二分类 κ 把"差半档"和"差四档"同罪，QWK 不会。二者必须同时报。
    """

    quadratic_weighted_kappa: float | None
    band_edges: list[float]
    n_bands: int
    n: int
    degenerate: bool = False
    kappa_ci: list[float] | None = None


class AbstentionStats(BaseModel):
    """弃权（CANNOT_ASSESS）处理方式必须显式披露，三种模式数值不可比。"""

    mode: AbstentionMode
    n_abstained: int
    coverage: float                  # 参与计算的样本占比
    n_used: int
    three_class_kappa: float | None = None


class CalibrationReport(BaseModel):
    judge_version: str
    n: int
    human_ceiling_kappa: float | None
    judge_vs_human_kappa: float | None
    agreement_rate: float
    per_class: dict[str, ClassMetrics]
    confusion_matrix: list[list[int]]
    by_length: dict[str, LengthBucketStats]
    bias_findings: dict[str, Any]
    pass_at_threshold: float
    threshold: float = 60.0
    rubric_hash: str = ""
    created_at: str = ""
    recommendation: str = ""

    # ---- v0.2 统计口径披露 ----
    labels: list[str] = list(BINARY_LABELS)
    judge_vs_human_kappa_ci: list[float] | None = None
    human_ceiling_kappa_ci: list[float] | None = None
    marginal: MarginalStats | None = None
    ordinal: OrdinalStats | None = None
    abstention: AbstentionStats | None = None
    ci_method: str = ""
    degenerate_reasons: list[str] = Field(default_factory=list)

    model_config = ConfigDict(extra="forbid")


class GateDecision(BaseModel):
    decision: Decision
    reason: str
    required_kappa: float
    observed_kappa: float
    gate_tier: Tier

    model_config = ConfigDict(extra="forbid")

    recalibration_interval_days: int = 1
    details: dict[str, Any] = Field(default_factory=dict)


class JudgeStatus(BaseModel):
    judge_version: str
    latest_kappa: float | None
    passes_hard_gate: bool
    gate_tier: Tier
    n: int
    last_calibrated_at: str | None
    recalibration_interval_days: int
    stale: bool
    notes: list[str] = Field(default_factory=list)
    rubric_hash: str = ""


class BucketSummary(BaseModel):
    n: int
    mean_score: float
    pass_rate: float
    high_score_ratio: float


class EvalRunResult(BaseModel):
    agent_version: str
    judge_version: str
    n: int
    pass_rate: float
    mean_score: float
    by_bucket: dict[str, BucketSummary]
    score_distribution: dict[str, float]
    trace_id: str
    rubric_hash: str
    sample_ids: list[str]
    failures: int = 0
    failure_details: list[dict[str, Any]] = Field(default_factory=list)
