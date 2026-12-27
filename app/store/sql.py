"""SQLAlchemy 审计落库实现。

表结构与内存实现一一对应；分数表按 (judge_version, sample_id) 唯一，
升级 judge 时整版失效（DELETE 该版本），历史报告保留、由上层标记 stale。
"""

from __future__ import annotations

import json
from collections.abc import Sequence

from sqlalchemy import (
    JSON,
    Float,
    Integer,
    String,
    Text,
    UniqueConstraint,
    create_engine,
    delete,
    select,
)
from sqlalchemy.orm import DeclarativeBase, Mapped, Session, mapped_column, sessionmaker

from app.domain.report import CalibrationReport, GateDecision
from app.domain.sample import EvalSample
from app.domain.score import HumanLabel, JudgeScore
from app.store.base import AuditStore


class Base(DeclarativeBase):
    pass


class SampleRow(Base):
    __tablename__ = "eval_samples"

    sample_id: Mapped[str] = mapped_column(String(128), primary_key=True)
    agent_input: Mapped[str] = mapped_column(Text)
    agent_output: Mapped[str] = mapped_column(Text)
    gold_answer: Mapped[str | None] = mapped_column(Text, nullable=True)
    reference_len: Mapped[int] = mapped_column(Integer)
    bucket: Mapped[str] = mapped_column(String(16))
    difficulty: Mapped[str] = mapped_column(String(16))
    agent_version: Mapped[str] = mapped_column(String(64))


class JudgeScoreRow(Base):
    __tablename__ = "judge_scores"
    __table_args__ = (UniqueConstraint("judge_version", "sample_id", name="uq_judge_sample"),)

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    sample_id: Mapped[str] = mapped_column(String(128), index=True)
    judge_version: Mapped[str] = mapped_column(String(160), index=True)
    total: Mapped[float] = mapped_column(Float)
    dimension_scores: Mapped[dict] = mapped_column(JSON)
    rubric_hash: Mapped[str] = mapped_column(String(64))


class HumanLabelRow(Base):
    __tablename__ = "human_labels"
    __table_args__ = (UniqueConstraint("rater_id", "sample_id", name="uq_rater_sample"),)

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    sample_id: Mapped[str] = mapped_column(String(128), index=True)
    rater_id: Mapped[str] = mapped_column(String(64), index=True)
    total: Mapped[float] = mapped_column(Float)
    label: Mapped[str] = mapped_column(String(8))
    blind: Mapped[bool] = mapped_column(default=True)
    notes: Mapped[str | None] = mapped_column(Text, nullable=True)


class ReportRow(Base):
    __tablename__ = "calibration_reports"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    judge_version: Mapped[str] = mapped_column(String(160), index=True)
    payload: Mapped[str] = mapped_column(Text)


class GateRow(Base):
    __tablename__ = "gate_decisions"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    candidate_version: Mapped[str] = mapped_column(String(64), index=True)
    payload: Mapped[str] = mapped_column(Text)


class SqlAuditStore(AuditStore):
    def __init__(self, db_url: str, echo: bool = False) -> None:
        self.engine = create_engine(db_url, echo=echo, future=True)
        Base.metadata.create_all(self.engine)
        self._session: sessionmaker[Session] = sessionmaker(bind=self.engine, expire_on_commit=False)

    # ---------- samples ----------
    def add_samples(self, samples: Sequence[EvalSample]) -> int:
        new = 0
        with self._session() as s:
            for smp in samples:
                if s.get(SampleRow, smp.sample_id) is None:
                    new += 1
                s.merge(
                    SampleRow(
                        sample_id=smp.sample_id,
                        agent_input=smp.agent_input,
                        agent_output=smp.agent_output,
                        gold_answer=smp.gold_answer,
                        reference_len=smp.reference_len,
                        bucket=smp.bucket,
                        difficulty=smp.difficulty,
                        agent_version=smp.agent_version,
                    )
                )
            s.commit()
        return new

    def list_samples(self) -> list[EvalSample]:
        with self._session() as s:
            rows = s.scalars(select(SampleRow).order_by(SampleRow.sample_id)).all()
            return [
                EvalSample(
                    sample_id=r.sample_id,
                    agent_input=r.agent_input,
                    agent_output=r.agent_output,
                    gold_answer=r.gold_answer,
                    reference_len=r.reference_len,
                    bucket=r.bucket,  # type: ignore[arg-type]
                    difficulty=r.difficulty,  # type: ignore[arg-type]
                    agent_version=r.agent_version,
                )
                for r in rows
            ]

    def get_sample(self, sample_id: str) -> EvalSample | None:
        with self._session() as s:
            r = s.get(SampleRow, sample_id)
            if r is None:
                return None
            return EvalSample(
                sample_id=r.sample_id,
                agent_input=r.agent_input,
                agent_output=r.agent_output,
                gold_answer=r.gold_answer,
                reference_len=r.reference_len,
                bucket=r.bucket,  # type: ignore[arg-type]
                difficulty=r.difficulty,  # type: ignore[arg-type]
                agent_version=r.agent_version,
            )

    # ---------- judge scores ----------
    def add_judge_scores(self, scores: Sequence[JudgeScore]) -> int:
        new = 0
        with self._session() as s:
            existing = {
                (r.judge_version, r.sample_id)
                for r in s.scalars(select(JudgeScoreRow)).all()
            }
            for sc in scores:
                key = (sc.judge_version, sc.sample_id)
                if key not in existing:
                    new += 1
                s.add(
                    JudgeScoreRow(
                        sample_id=sc.sample_id,
                        judge_version=sc.judge_version,
                        total=sc.total,
                        dimension_scores=sc.dimension_scores,
                        rubric_hash=sc.rubric_hash,
                    )
                )
            s.commit()
        return new

    def list_judge_scores(self, judge_version: str | None = None) -> list[JudgeScore]:
        with self._session() as s:
            stmt = select(JudgeScoreRow).order_by(JudgeScoreRow.judge_version, JudgeScoreRow.sample_id)
            if judge_version:
                stmt = stmt.where(JudgeScoreRow.judge_version == judge_version)
            return [
                JudgeScore(
                    sample_id=r.sample_id,
                    judge_version=r.judge_version,
                    total=r.total,
                    dimension_scores=r.dimension_scores,
                    rubric_hash=r.rubric_hash,
                )
                for r in s.scalars(stmt).all()
            ]

    # ---------- human labels ----------
    def add_human_labels(self, labels: Sequence[HumanLabel]) -> int:
        new = 0
        with self._session() as s:
            existing = {(r.rater_id, r.sample_id) for r in s.scalars(select(HumanLabelRow)).all()}
            for hl in labels:
                if (hl.rater_id, hl.sample_id) not in existing:
                    new += 1
                s.add(
                    HumanLabelRow(
                        sample_id=hl.sample_id,
                        rater_id=hl.rater_id,
                        total=hl.total,
                        label=hl.label,
                        blind=hl.blind,
                        notes=hl.notes,
                    )
                )
            s.commit()
        return new

    def list_human_labels(self) -> list[HumanLabel]:
        with self._session() as s:
            rows = s.scalars(select(HumanLabelRow).order_by(HumanLabelRow.rater_id, HumanLabelRow.sample_id)).all()
            return [
                HumanLabel(
                    sample_id=r.sample_id,
                    rater_id=r.rater_id,
                    total=r.total,
                    label=r.label,  # type: ignore[arg-type]
                    blind=bool(r.blind),
                    notes=r.notes,
                )
                for r in rows
            ]

    # ---------- reports / gates ----------
    def save_report(self, report: CalibrationReport) -> None:
        with self._session() as s:
            s.add(ReportRow(judge_version=report.judge_version, payload=report.model_dump_json()))
            s.commit()

    def list_reports(self) -> list[CalibrationReport]:
        with self._session() as s:
            rows = s.scalars(select(ReportRow).order_by(ReportRow.id)).all()
            return [CalibrationReport.model_validate_json(r.payload) for r in rows]

    def latest_report(self, judge_version: str | None = None) -> CalibrationReport | None:
        with self._session() as s:
            stmt = select(ReportRow).order_by(ReportRow.id.desc()).limit(1)
            if judge_version:
                stmt = select(ReportRow).where(ReportRow.judge_version == judge_version).order_by(
                    ReportRow.id.desc()
                ).limit(1)
            row = s.scalars(stmt).first()
            return CalibrationReport.model_validate_json(row.payload) if row else None

    def save_gate_decision(self, decision: GateDecision, candidate_version: str) -> None:
        with self._session() as s:
            s.add(GateRow(candidate_version=candidate_version, payload=json.dumps(decision.model_dump(), ensure_ascii=False)))
            s.commit()

    def list_gate_decisions(self) -> list[dict[str, object]]:
        with self._session() as s:
            rows = s.scalars(select(GateRow).order_by(GateRow.id)).all()
            out: list[dict[str, object]] = []
            for r in rows:
                payload = json.loads(r.payload)
                payload["candidate_version"] = r.candidate_version
                out.append(payload)
            return out

    # ---------- invalidation ----------
    def invalidate_judge(self, judge_version: str) -> int:
        with self._session() as s:
            count = len(s.scalars(select(JudgeScoreRow).where(JudgeScoreRow.judge_version == judge_version)).all())
            s.execute(delete(JudgeScoreRow).where(JudgeScoreRow.judge_version == judge_version))
            s.commit()
            return count

    def known_judge_versions(self) -> list[str]:
        with self._session() as s:
            versions = set(s.scalars(select(JudgeScoreRow.judge_version)).all())
            versions |= set(s.scalars(select(ReportRow.judge_version)).all())
            return sorted(v for v in versions if v)
