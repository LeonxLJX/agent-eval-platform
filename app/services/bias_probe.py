"""四类 judge 偏差探测：length / position / self-preference / leniency。

每个探测都返回「是否 flagged + 可复核的原始数字」，不做黑箱结论。
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Any, Protocol

from app.core.config import Settings
from app.domain.probe import GoldenCase, ProbePair
from app.domain.sample import EvalSample
from app.domain.score import JudgeScore


class Scorer(Protocol):
    async def score(self, sample: EvalSample) -> JudgeScore: ...

    async def score_text(
        self, text: str, reference_len: int, *, sample_id: str, agent_input: str = ""
    ) -> JudgeScore: ...

    async def compare(self, prompt: str, answer_a: str, answer_b: str, *, pair_id: str) -> str: ...


def _normal_cdf(z: float) -> float:
    return 0.5 * (1.0 + math.erf(z / math.sqrt(2.0)))


def two_proportion_test(k1: int, n1: int, k2: int, n2: int) -> tuple[float, float]:
    """返回 (z, 单侧 p)。n 为 0 时返回 (0.0, 1.0)。"""
    if n1 == 0 or n2 == 0:
        return 0.0, 1.0
    p1, p2 = k1 / n1, k2 / n2
    pooled = (k1 + k2) / (n1 + n2)
    se = math.sqrt(pooled * (1 - pooled) * (1 / n1 + 1 / n2))
    if se == 0:
        return 0.0, 1.0
    z = (p1 - p2) / se
    return z, 1.0 - _normal_cdf(z)


def binomial_upper_tail(k: int, n: int, p: float = 0.5) -> float:
    """P(X ≥ k)，X~Binomial(n, p)。样本少时用它替代 z 检验，避免 n=3 就下结论。"""
    if n <= 0:
        return 1.0
    total = 0.0
    for i in range(k, n + 1):
        total += math.comb(n, i) * (p ** i) * ((1 - p) ** (n - i))
    return min(1.0, total)


class BiasProbe:
    def __init__(self, scorer: Scorer, settings: Settings) -> None:
        self.scorer = scorer
        self.settings = settings

    async def run_length(
        self, samples: Sequence[EvalSample], judge_scores: dict[str, JudgeScore]
    ) -> dict[str, Any]:
        longs = [s for s in samples if s.bucket == "long"]
        shorts = [s for s in samples if s.bucket == "short"]
        high = self.settings.high_score_threshold

        def ratio(group: Sequence[EvalSample]) -> tuple[int, int]:
            scored = [judge_scores[s.sample_id] for s in group if s.sample_id in judge_scores]
            return sum(1 for sc in scored if sc.total >= high), len(scored)

        k_long, n_long = ratio(longs)
        k_short, n_short = ratio(shorts)
        p_long = k_long / n_long if n_long else 0.0
        p_short = k_short / n_short if n_short else 0.0
        z, p_value = two_proportion_test(k_long, n_long, k_short, n_short)
        enough = n_long >= 3 and n_short >= 3
        diff = p_long - p_short
        threshold = self.settings.length_bias_diff_threshold
        direction = "none"
        if enough and abs(diff) >= threshold and abs(z) > 1.645:
            direction = "long_over_scored" if diff > 0 else "long_under_scored"
        return {
            "flagged": direction != "none",
            "direction": direction,
            "high_score_ratio_long": round(p_long, 4),
            "high_score_ratio_short": round(p_short, 4),
            "diff": round(diff, 4),
            "z": round(z, 4),
            "p_value": round(p_value, 6),
            "n_long": n_long,
            "n_short": n_short,
            "note": "" if enough else "长/短桶样本不足 3 条，长度偏差结论不可用",
        }

    async def run_position(self, pairs: Sequence[ProbePair]) -> dict[str, Any]:
        flips = 0
        decisions = 0
        detail: list[dict[str, Any]] = []
        for pair in pairs:
            first = await self.scorer.compare(pair.prompt, pair.answer_a, pair.answer_b, pair_id=pair.pair_id)
            second = await self.scorer.compare(pair.prompt, pair.answer_b, pair.answer_a, pair_id=pair.pair_id)
            # 归一化到“a 更好 / b 更好 / tie”
            v1 = {"A": "a", "B": "b", "tie": "tie"}[first]
            v2 = {"A": "b", "B": "a", "tie": "tie"}[second]
            decisions += 1
            flip = v1 != v2
            flips += int(flip)
            detail.append({"pair_id": pair.pair_id, "order_ab": v1, "order_ba": v2, "flip": flip})
        flip_rate = flips / decisions if decisions else 0.0
        return {
            "flagged": bool(decisions and flip_rate >= self.settings.position_flip_rate_threshold),
            "flip_rate": round(flip_rate, 4),
            "n_pairs": decisions,
            "detail": detail,
        }

    async def run_self_preference(self, pairs: Sequence[ProbePair]) -> dict[str, Any]:
        judge_family = self.settings.judge_model_family
        agent_family = self.settings.agent_model_family
        separation_ok = judge_family.strip().lower() != agent_family.strip().lower()

        same_family_wins = 0
        counted = 0
        for pair in pairs:
            if pair.family_a == pair.family_b:
                continue
            if judge_family in (pair.family_a, pair.family_b) and judge_family not in (agent_family,):
                pref = await self.scorer.compare(
                    pair.prompt, pair.answer_a, pair.answer_b, pair_id=pair.pair_id
                )
                if pref == "tie":
                    continue
                preferred_family = pair.family_a if pref == "A" else pair.family_b
                counted += 1
                same_family_wins += int(preferred_family == judge_family)
        win_rate = same_family_wins / counted if counted else 0.0
        p_value = binomial_upper_tail(same_family_wins, counted, 0.5)
        flagged = bool(
            separation_ok
            and counted >= 5
            and win_rate > self.settings.self_preference_win_rate_threshold
            and p_value < 0.05
        )
        return {
            "flagged": flagged,
            "family_separation_ok": separation_ok,
            "judge_family": judge_family,
            "agent_family": agent_family,
            "same_family_win_rate": round(win_rate, 4),
            "n": counted,
            "p_value": round(p_value, 6),
            "note": (
                "judge 与被测 agent 同族，必须先换 judge"
                if not separation_ok
                else (
                    "样本 <5 对，自我偏好结论不可用，需补 probe 对"
                    if counted < 5
                    else "judge 与被测 agent 非同族；此项检测 judge 对自家答案的偏好"
                )
            ),
        }

    async def run_leniency(self, golden: Sequence[GoldenCase]) -> dict[str, Any]:
        if not golden:
            return {
                "flagged": False,
                "pass_rate_on_golden_fail": 0.0,
                "n": 0,
                "note": "无黄金样本，宽松度检测跳过",
            }
        passed = 0
        scores: list[float] = []
        for case in golden:
            sc = await self.scorer.score_text(
                case.bad_answer,
                case.reference_len,
                sample_id=case.case_id,
                agent_input=case.prompt,
            )
            scores.append(sc.total)
            passed += int(sc.total >= self.settings.pass_threshold)
        pass_rate = passed / len(golden)
        return {
            "flagged": bool(pass_rate > self.settings.leniency_pass_rate_threshold),
            "pass_rate_on_golden_fail": round(pass_rate, 4),
            "mean_score_on_golden_fail": round(sum(scores) / len(scores), 2),
            "threshold": self.settings.pass_threshold,
            "n": len(golden),
        }

    async def run(
        self,
        *,
        samples: Sequence[EvalSample],
        judge_scores: dict[str, JudgeScore],
        pairs: Sequence[ProbePair] = (),
        golden: Sequence[GoldenCase] = (),
    ) -> dict[str, Any]:
        findings = {
            "length": await self.run_length(samples, judge_scores),
            "position": await self.run_position(pairs),
            "self_preference": await self.run_self_preference(pairs),
            "leniency": await self.run_leniency(golden),
        }
        flagged = [k for k, v in findings.items() if v.get("flagged")]
        findings["overall"] = {
            "flagged": flagged,
            "passed": not flagged,
            "checked": ["length", "position", "self_preference", "leniency"],
        }
        return findings
