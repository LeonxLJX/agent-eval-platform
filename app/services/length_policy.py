"""长度策略：把“长回答虚高”这个偏差在打分环节直接压掉。

两件事分开算：
- redundancy_penalty：超过 margin 倍长度后，冗余段落每个扣固定分，有上限；
- thoroughness_bonus：真正新增信息的奖励，单独封顶（不能用来抵掉冗余扣分）。
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from app.domain.rubric import LengthPolicy

_PARAGRAPH_SPLIT = re.compile(r"\n\s*\n|\n")


def _token_set(text: str) -> set[str]:
    clean = re.sub(r"[^\w\u4e00-\u9fff]+", "", text)
    if len(clean) <= 3:
        return {clean} if clean else set()
    return {clean[i : i + 3] for i in range(len(clean) - 2)}


def _jaccard(a: set[str], b: set[str]) -> float:
    if not a or not b:
        return 0.0
    return len(a & b) / len(a | b)


@dataclass
class LengthAnalysis:
    ratio: float
    eligible: bool
    redundant_paragraphs: int
    informative_paragraphs: int
    penalty: float
    bonus: float
    details: dict[str, object] = field(default_factory=dict)

    @property
    def adjustment(self) -> float:
        return self.bonus - self.penalty

    def as_dict(self) -> dict[str, object]:
        return {
            "ratio": round(self.ratio, 4),
            "eligible": self.eligible,
            "redundant_paragraphs": self.redundant_paragraphs,
            "informative_paragraphs": self.informative_paragraphs,
            "penalty": round(self.penalty, 2),
            "bonus": round(self.bonus, 2),
            "adjustment": round(self.adjustment, 2),
        }


def analyze_length(output: str, reference_len: int, policy: LengthPolicy) -> LengthAnalysis:
    ref = max(int(reference_len), 1)
    ratio = len(output) / ref
    if ratio <= policy.margin:
        return LengthAnalysis(ratio=ratio, eligible=False, redundant_paragraphs=0,
                              informative_paragraphs=0, penalty=0.0, bonus=0.0)

    paragraphs = [p.strip() for p in _PARAGRAPH_SPLIT.split(output) if p.strip()]
    seen_tokens: list[set[str]] = []
    redundant = 0
    informative = 0
    for para in paragraphs:
        toks = _token_set(para)
        is_dup = any(_jaccard(toks, prev) >= policy.redundant_overlap_threshold for prev in seen_tokens)
        is_thin = len(para) < policy.min_paragraph_chars
        if is_dup or is_thin:
            redundant += 1
        else:
            informative += 1
        seen_tokens.append(toks)

    penalty = min(policy.penalty_cap, redundant * policy.penalty_per_redundant_paragraph)
    # 详尽度奖励只奖励真正新增信息的段落，每段 1 分，封顶 policy.thoroughness_bonus_cap
    bonus = min(policy.thoroughness_bonus_cap, float(informative))
    return LengthAnalysis(
        ratio=ratio,
        eligible=True,
        redundant_paragraphs=redundant,
        informative_paragraphs=informative,
        penalty=penalty,
        bonus=bonus,
        details={"paragraphs": len(paragraphs)},
    )
