"""打分与人工标注模型。"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

LabelValue = Literal["pass", "fail", "cannot_assess"]


class JudgeScore(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    sample_id: str
    judge_version: str
    total: float = Field(ge=0.0, le=100.0)
    dimension_scores: dict[str, float]
    rubric_hash: str
    # judge 允许弃权：证据不足时给 CANNOT_ASSESS，而不是被迫二选一
    abstained: bool = False
    abstain_reason: str | None = None

    def as_label(self, threshold: float, recode_abstain_as_fail: bool = False) -> LabelValue:
        if self.abstained:
            return "fail" if recode_abstain_as_fail else "cannot_assess"
        return "pass" if self.total >= threshold else "fail"


class HumanLabel(BaseModel):
    """双盲人工标注。blind 必须为 True —— 标注员看不到 judge 分数。

    label 允许 `cannot_assess`：人工标注员遇到"看材料也判不了"的样本时也要能弃权，
    否则三分类一致性无从计算。
    """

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
