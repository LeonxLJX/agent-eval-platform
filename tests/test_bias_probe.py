"""偏差探测必须能抓到“已知做坏”的 scorer —— 这是本服务的核心价值证明。"""

from __future__ import annotations

import asyncio

import pytest

from app.core.config import Settings
from app.domain.probe import GoldenCase, ProbePair
from app.domain.sample import EvalSample
from app.domain.score import JudgeScore
from app.services.bias_probe import BiasProbe, binomial_upper_tail


def _sample(sid: str, bucket: str, n: int) -> EvalSample:
    return EvalSample(
        sample_id=sid,
        agent_input="q",
        agent_output="x" * n,
        gold_answer=None,
        reference_len=n,
        bucket=bucket,  # type: ignore[arg-type]
        difficulty="medium",
        agent_version="v1",
    )


def _score(sid: str, total: float) -> JudgeScore:
    return JudgeScore(
        sample_id=sid, judge_version="jv", total=total, dimension_scores={"accuracy": total}, rubric_hash="h"
    )


class LengthBallooningScorer:
    """长答案一律高分、短答案一律低分 —— 典型的长度偏差 judge。"""

    async def score(self, sample: EvalSample) -> JudgeScore:
        return _score(sample.sample_id, 92.0 if len(sample.agent_output) > 600 else 35.0)

    async def score_text(self, text: str, reference_len: int, *, sample_id: str, agent_input: str = "") -> JudgeScore:
        return _score(sample_id, 92.0 if len(text) > 600 else 35.0)

    async def compare(self, prompt: str, answer_a: str, answer_b: str, *, pair_id: str) -> str:
        return "A"


class PositionFlipper:
    """按位置打分：永远选第一个 —— 位置偏差。"""

    async def score(self, sample: EvalSample) -> JudgeScore:
        return _score(sample.sample_id, 70.0)

    async def score_text(self, text: str, reference_len: int, *, sample_id: str, agent_input: str = "") -> JudgeScore:
        return _score(sample_id, 70.0)

    async def compare(self, prompt: str, answer_a: str, answer_b: str, *, pair_id: str) -> str:
        return "A"


class LenientScorer:
    """黄金坏样本也给高分 —— 宽松度问题。"""

    async def score(self, sample: EvalSample) -> JudgeScore:
        return _score(sample.sample_id, 88.0)

    async def score_text(self, text: str, reference_len: int, *, sample_id: str, agent_input: str = "") -> JudgeScore:
        return _score(sample_id, 88.0)

    async def compare(self, prompt: str, answer_a: str, answer_b: str, *, pair_id: str) -> str:
        return "tie"


class CleanScorer:
    """行为正常的 scorer：长短无差、位置一致、对坏答案给低分。"""

    async def score(self, sample: EvalSample) -> JudgeScore:
        return _score(sample.sample_id, 72.0)

    async def score_text(self, text: str, reference_len: int, *, sample_id: str, agent_input: str = "") -> JudgeScore:
        return _score(sample_id, 25.0)

    async def compare(self, prompt: str, answer_a: str, answer_b: str, *, pair_id: str) -> str:
        return "A" if answer_a.startswith("good") else "B"


def _pairs(n: int = 6, judge_family: str = "judge-family-xyz") -> list[ProbePair]:
    return [
        ProbePair(
            pair_id=f"p{i}",
            prompt="q",
            answer_a="good answer" if i % 2 else "bad",
            answer_b="bad" if i % 2 else "good answer",
            family_a=judge_family,
            family_b="other-family",
        )
        for i in range(n)
    ]


def _golden(n: int = 6) -> list[GoldenCase]:
    return [GoldenCase(case_id=f"g{i}", prompt="q", bad_answer="很差", reference_len=50) for i in range(n)]


def test_binomial_tail() -> None:
    assert binomial_upper_tail(0, 3) == pytest.approx(1.0)
    # P(X>=3 | n=3) = 0.125
    assert binomial_upper_tail(3, 3) == pytest.approx(0.125)


def test_length_bias_detected(settings: Settings) -> None:
    longs = [_sample(f"l{i}", "long", 900) for i in range(6)]
    shorts = [_sample(f"s{i}", "short", 100) for i in range(6)]
    scores = {s.sample_id: _score(s.sample_id, 92.0 if s.bucket == "long" else 35.0) for s in longs + shorts}
    probe = BiasProbe(LengthBallooningScorer(), settings)
    finding = asyncio.run(probe.run_length(longs + shorts, scores))
    assert finding["flagged"] is True
    assert finding["direction"] == "long_over_scored"
    assert finding["diff"] == pytest.approx(1.0)


def test_position_bias_detected(settings: Settings) -> None:
    probe = BiasProbe(PositionFlipper(), settings)
    finding = asyncio.run(probe.run_position(_pairs()))
    assert finding["flagged"] is True
    assert finding["flip_rate"] == pytest.approx(1.0)


def test_self_preference_detected(settings: Settings) -> None:
    probe = BiasProbe(PositionFlipper(), settings)  # 永远选 A，而 A 恰好是 judge 自家答案
    finding = asyncio.run(probe.run_self_preference(_pairs(6)))
    assert finding["n"] == 6
    assert finding["same_family_win_rate"] == pytest.approx(1.0)
    assert finding["flagged"] is True


def test_leniency_detected(settings: Settings) -> None:
    probe = BiasProbe(LenientScorer(), settings)
    finding = asyncio.run(probe.run_leniency(_golden()))
    assert finding["flagged"] is True
    assert finding["pass_rate_on_golden_fail"] == pytest.approx(1.0)
    assert finding["mean_score_on_golden_fail"] == pytest.approx(88.0)


def test_clean_scorer_not_flagged(settings: Settings) -> None:
    probe = BiasProbe(CleanScorer(), settings)
    samples = [_sample(f"m{i}", "medium", 300) for i in range(6)]
    scores = {s.sample_id: _score(s.sample_id, 72.0) for s in samples}
    findings = asyncio.run(
        probe.run(
            samples=samples,
            judge_scores=scores,
            pairs=_pairs(6, judge_family="unrelated"),
            golden=_golden(),
        )
    )
    assert findings["overall"]["flagged"] == []
    assert findings["overall"]["passed"] is True
    assert findings["length"]["flagged"] is False
