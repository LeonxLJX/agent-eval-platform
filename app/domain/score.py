"""打分与人工标注模型。"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

LabelValue = Literal["pass", "fail"]


class JudgeScore(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    sample_id: str
    judge_version: str
    total: float = Field(ge=0.0, le=100.0)
    dimension_scores: dict[str, float]
    rubric_hash: str

    def as_label(self, threshold: float) -> LabelValue:
        return "pass" if self.total >= threshold else "fail"


class HumanLabel(BaseModel):
    """双盲人工标注。blind 必须为 True —— 标注员看不到 judge 分数。"""

    model_config = ConfigDict(frozen=True, extra="forbid")

    sample_id: str
    rater_id: str
    total: float = Field(ge=0.0, le=100.0)
    label: LabelValue
    blind: bool = True
    notes: str | None = None

    @field_validator("blind")
    @classmethod
    def _must_be_blind(cls, v: bool) -> bool:
        if v is not True:
            raise ValueError("HumanLabel.blind must be True：校准链路只接受双盲标注")
        return v
