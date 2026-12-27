"""偏差探测用的小数据模型。"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict


class ProbePair(BaseModel):
    """位置偏差 / 自我偏好探测用的一对候选回答。"""

    model_config = ConfigDict(extra="forbid")

    pair_id: str
    prompt: str
    answer_a: str
    answer_b: str
    family_a: str = "family-a"
    family_b: str = "family-b"


class GoldenCase(BaseModel):
    """宽松度探测：已知应当判 fail 的“黄金坏样本”。"""

    model_config = ConfigDict(extra="forbid")

    case_id: str
    prompt: str
    bad_answer: str
    reference_len: int = 120
    expected_label: Literal["fail"] = "fail"
    reason: str = ""
