"""进程内审计存储（开发 / demo 默认实现；接口与 SQL 实现完全一致）。"""

from __future__ import annotations

import threading
from collections.abc import Sequence

from app.domain.report import CalibrationReport, GateDecision
from app.domain.sample import EvalSample
from app.domain.score import HumanLabel, JudgeScore
from app.store.base import AuditStore


class MemoryAuditStore(AuditStore):
    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._samples: dict[str, EvalSample] = {}
        self._judge_scores: dict[tuple[str, str], JudgeScore] = {}
        self._human_labels: dict[tuple[str, str, str], HumanLabel] = {}
        self._reports: list[CalibrationReport] = []
        self._gates: list[dict[str, object]] = []
        self._invalidated_versions: set[str] = set()

    # ---------- samples ----------
    def add_samples(self, samples: Sequence[EvalSample]) -> int:
        with self._lock:
            new = 0
            for s in samples:
                if s.sample_id not in self._samples:
                    new += 1
                self._samples[s.sample_id] = s
            return new

    def list_samples(self) -> list[EvalSample]:
        with self._lock:
            return [self._samples[k] for k in sorted(self._samples)]

    def get_sample(self, sample_id: str) -> EvalSample | None:
        with self._lock:
            return self._samples.get(sample_id)

    # ---------- judge scores ----------
    def add_judge_scores(self, scores: Sequence[JudgeScore]) -> int:
        with self._lock:
            n = 0
            for sc in scores:
                key = (sc.judge_version, sc.sample_id)
                if key not in self._judge_scores:
                    n += 1
                self._judge_scores[key] = sc
            return n

    def list_judge_scores(self, judge_version: str | None = None) -> list[JudgeScore]:
        with self._lock:
            items = [
                sc
                for (ver, _sid), sc in sorted(self._judge_scores.items())
                if judge_version is None or ver == judge_version
            ]
            return items

    # ---------- human labels ----------
    def add_human_labels(self, labels: Sequence[HumanLabel]) -> int:
        with self._lock:
            n = 0
            for hl in labels:
                # 幂等：同一 (rater, sample) 重复写入不产生重复标注
                key = (hl.rater_id, hl.sample_id, "")
                if key not in self._human_labels:
                    n += 1
                self._human_labels[key] = hl
            return n

    def list_human_labels(self) -> list[HumanLabel]:
        with self._lock:
            return [self._human_labels[k] for k in sorted(self._human_labels)]

    # ---------- reports / gates ----------
    def save_report(self, report: CalibrationReport) -> None:
        with self._lock:
            self._reports.append(report)

    def list_reports(self) -> list[CalibrationReport]:
        with self._lock:
            return list(self._reports)

    def latest_report(self, judge_version: str | None = None) -> CalibrationReport | None:
        with self._lock:
            for rep in reversed(self._reports):
                if judge_version is None or rep.judge_version == judge_version:
                    return rep
            return None

    def save_gate_decision(self, decision: GateDecision, candidate_version: str) -> None:
        with self._lock:
            self._gates.append(
                {"candidate_version": candidate_version, **decision.model_dump()}
            )

    def list_gate_decisions(self) -> list[dict[str, object]]:
        with self._lock:
            return list(self._gates)

    # ---------- invalidation ----------
    def invalidate_judge(self, judge_version: str) -> int:
        with self._lock:
            keys = [k for k in self._judge_scores if k[0] == judge_version]
            for k in keys:
                del self._judge_scores[k]
            self._invalidated_versions.add(judge_version)
            return len(keys)

    def known_judge_versions(self) -> list[str]:
        with self._lock:
            versions = {ver for (ver, _sid) in self._judge_scores}
            versions |= {rep.judge_version for rep in self._reports}
            return sorted(versions)
