"""分层抽样：按 (bucket, difficulty, agent_version) 分桶，hard case 过采样，seed 可复现。"""

from __future__ import annotations

import math
import random
from collections import defaultdict
from collections.abc import Sequence

from app.domain.sample import DIFFICULTY_ORDER, EvalSample


def _bucket_key(sample: EvalSample) -> tuple[str, str, str]:
    return (sample.bucket, sample.difficulty, sample.agent_version)


def stratified_sample(
    samples: Sequence[EvalSample],
    *,
    min_per_bucket: int = 6,
    hard_oversample_ratio: float = 2.0,
    seed: int = 42,
    max_total: int | None = None,
    buckets: Sequence[str] | None = None,
    agent_version: str | None = None,
) -> list[EvalSample]:
    """返回被选中的样本（按 sample_id 排序，保证输出稳定可 diff）。

    规则：
    1. 每个 (bucket, difficulty, agent_version) 组至少取 min_per_bucket 条；
    2. difficulty == hard 的组目标量 × hard_oversample_ratio（不超过组内总量）；
    3. 组内随机抽取用固定 seed，重跑结果一致；
    4. max_total 做全局裁剪时，先丢 easy，再丢 medium，最后才动 hard。
    """
    pool = list(samples)
    if agent_version:
        pool = [s for s in pool if s.agent_version == agent_version]
    if buckets:
        wanted = set(buckets)
        pool = [s for s in pool if s.bucket in wanted]
    if not pool:
        return []

    rng = random.Random(seed)
    groups: dict[tuple[str, str, str], list[EvalSample]] = defaultdict(list)
    for s in pool:
        groups[_bucket_key(s)].append(s)

    selected: list[EvalSample] = []
    for key in sorted(groups):
        bucket, difficulty, _version = key
        members = sorted(groups[key], key=lambda s: s.sample_id)
        target = max(min_per_bucket, math.ceil(len(members) * 0.5))
        if difficulty == "hard":
            target = math.ceil(target * hard_oversample_ratio)
        target = min(target, len(members))
        selected.extend(rng.sample(members, target))

    selected = sorted(selected, key=lambda s: s.sample_id)

    if max_total is not None and len(selected) > max_total:
        # 先裁 easy，再裁 medium，最后才动 hard
        rank = {d: i for i, d in enumerate(DIFFICULTY_ORDER)}
        ordered = sorted(selected, key=lambda s: (-rank[s.difficulty], s.sample_id))
        keep_ids = {s.sample_id for s in ordered[:max_total]}
        selected = [s for s in selected if s.sample_id in keep_ids]

    return selected


def bucket_coverage(selected: Sequence[EvalSample]) -> dict[str, int]:
    counts: dict[str, int] = defaultdict(int)
    for s in selected:
        counts[s.bucket] += 1
    return dict(counts)
