"""评测样本模型。

关键约束：gold_answer 只允许出现在人工标注链路，
任何进入 judge 的请求必须走 `public_view()`（字段级白名单，而不是黑名单删除）。
"""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

Bucket = Literal["short", "medium", "long"]
Difficulty = Literal["easy", "medium", "hard"]

SHORT_MAX = 300
MEDIUM_MAX = 900

BUCKET_ORDER: tuple[str, ...] = ("short", "medium", "long")
DIFFICULTY_ORDER: tuple[str, ...] = ("easy", "medium", "hard")


class EvalSample(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    sample_id: str
    agent_input: str
    agent_output: str
    gold_answer: str | None = None
    reference_len: int = Field(ge=0)
    bucket: Bucket
    difficulty: Difficulty
    agent_version: str

    @field_validator("sample_id")
    @classmethod
    def _non_empty_id(cls, v: str) -> str:
        if not v.strip():
            raise ValueError("sample_id must be non-empty")
        return v

    @staticmethod
    def bucket_for_length(n: int) -> str:
        if n <= SHORT_MAX:
            return "short"
        if n <= MEDIUM_MAX:
            return "medium"
        return "long"

    def with_output(self, new_output: str, agent_version: str | None = None) -> "EvalSample":
        """被测 agent 重新作答后派生一条新样本（评测链路只换输出，不碰 gold）。"""
        return self.model_copy(
            update={
                "agent_output": new_output,
                "agent_version": agent_version or self.agent_version,
                "reference_len": max(len(new_output), 1),
            }
        )

    def public_view(self) -> dict[str, Any]:
        """送进 judge 的唯一入口：字段级白名单，结构上不含参考答案。"""
        return {
            "sample_id": self.sample_id,
            "agent_input": self.agent_input,
            "agent_output": self.agent_output,
            "reference_len": self.reference_len,
            "bucket": self.bucket,
            "difficulty": self.difficulty,
            "agent_version": self.agent_version,
        }

    def labeling_view(self) -> dict[str, Any]:
        """人工标注用：包含 gold_answer，供标注员参考。"""
        payload = self.public_view()
        payload["gold_answer"] = self.gold_answer
        return payload
