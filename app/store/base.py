"""审计存储接口：所有落库实现都必须是「只追加 + 可追溯」，不得原地改分数。"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Sequence

from app.domain.report import CalibrationReport, GateDecision
from app.domain.sample import EvalSample
from app.domain.score import HumanLabel, JudgeScore


class AuditStore(ABC):
    @abstractmethod
    def add_samples(self, samples: Sequence[EvalSample]) -> int: ...

    @abstractmethod
    def list_samples(self) -> list[EvalSample]: ...

    @abstractmethod
    def get_sample(self, sample_id: str) -> EvalSample | None: ...

    @abstractmethod
    def add_judge_scores(self, scores: Sequence[JudgeScore]) -> int: ...

    @abstractmethod
    def list_judge_scores(self, judge_version: str | None = None) -> list[JudgeScore]: ...

    @abstractmethod
    def add_human_labels(self, labels: Sequence[HumanLabel]) -> int: ...

    @abstractmethod
    def list_human_labels(self) -> list[HumanLabel]: ...

    @abstractmethod
    def save_report(self, report: CalibrationReport) -> None: ...

    @abstractmethod
    def list_reports(self) -> list[CalibrationReport]: ...

    @abstractmethod
    def latest_report(self, judge_version: str | None = None) -> CalibrationReport | None: ...

    @abstractmethod
    def save_gate_decision(self, decision: GateDecision, candidate_version: str) -> None: ...

    @abstractmethod
    def list_gate_decisions(self) -> list[dict[str, object]]: ...

    @abstractmethod
    def invalidate_judge(self, judge_version: str) -> int:
        """judge 升级时调用：清空该版本分数，返回失效条数（历史报告保留但标记 stale）。"""

    @abstractmethod
    def known_judge_versions(self) -> list[str]: ...
