"""报告与门禁决策模型。字段名即对外契约，前端/数仓按此消费。"""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

Decision = Literal["pass", "block", "needs_human"]
Tier = Literal["screening", "soft_gate", "hard_gate"]
LABELS: tuple[str, ...] = ("pass", "fail")


class ClassMetrics(BaseModel):
    precision: float
    recall: float
    f1: float


class LengthBucketStats(BaseModel):
    kappa: float
    n: int
    high_score_ratio: float


class CalibrationReport(BaseModel):
    judge_version: str
    n: int
    human_ceiling_kappa: float
    judge_vs_human_kappa: float
    agreement_rate: float
    per_class: dict[str, ClassMetrics]
    confusion_matrix: list[list[int]]
    by_length: dict[str, LengthBucketStats]
    bias_findings: dict[str, Any]
    pass_at_threshold: float
    # 以下为扩展字段（有默认值，不破坏契约）
    threshold: float = 60.0
    rubric_hash: str = ""
    created_at: str = ""
    recommendation: str = ""

    model_config = ConfigDict(extra="forbid")


class GateDecision(BaseModel):
    decision: Decision
    reason: str
    required_kappa: float
    observed_kappa: float
    gate_tier: Tier

    model_config = ConfigDict(extra="forbid")

    # 扩展字段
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
