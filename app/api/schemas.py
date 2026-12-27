"""对外请求模型（响应模型复用 app.domain.report）。"""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, ConfigDict, Field


class EvalRunRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    agent_version: str | None = None
    sample_ids: list[str] | None = None
    filters: dict[str, Any] | None = Field(
        default=None, description="按字段过滤样本，如 {'bucket': 'long', 'difficulty': 'hard'}"
    )
    sample_size: int | None = Field(default=None, ge=1, le=2000)


class CalibrateRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    judge_version: str | None = None
    n: int | None = Field(default=None, ge=2, le=2000)
    buckets: list[str] | None = None


class GateCheckRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    candidate_version: str
    target_tier: str | None = None
    judge_version: str | None = None
    judge_upgraded: bool = False


class InvalidateRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    judge_version: str
    reason: str | None = None
