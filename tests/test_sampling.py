"""分层抽样：桶覆盖、hard 过采样、seed 可复现、max_total 优先裁 easy。"""

from __future__ import annotations

from app.domain.sample import EvalSample
from app.services.sampling import bucket_coverage, stratified_sample


def _make(sample_id: str, bucket: str, difficulty: str, version: str = "v1") -> EvalSample:
    return EvalSample(
        sample_id=sample_id,
        agent_input="q",
        agent_output="a" * (100 if bucket == "short" else 1000),
        gold_answer=None,
        reference_len=100,
        bucket=bucket,  # type: ignore[arg-type]
        difficulty=difficulty,  # type: ignore[arg-type]
        agent_version=version,
    )


def _pool() -> list[EvalSample]:
    pool: list[EvalSample] = []
    for i in range(12):
        pool.append(_make(f"short-e{i:02d}", "short", "easy"))
        pool.append(_make(f"short-h{i:02d}", "short", "hard"))
        pool.append(_make(f"long-e{i:02d}", "long", "easy"))
        pool.append(_make(f"long-h{i:02d}", "long", "hard"))
    return pool


def test_coverage_and_min_per_bucket() -> None:
    picked = stratified_sample(_pool(), min_per_bucket=3, seed=7)
    cov = bucket_coverage(picked)
    assert set(cov) == {"short", "long"}
    assert min(cov.values()) >= 3


def test_deterministic_with_same_seed() -> None:
    a = stratified_sample(_pool(), min_per_bucket=2, seed=42)
    b = stratified_sample(_pool(), min_per_bucket=2, seed=42)
    assert [s.sample_id for s in a] == [s.sample_id for s in b]


def test_hard_cases_are_oversampled() -> None:
    picked = stratified_sample(_pool(), min_per_bucket=2, hard_oversample_ratio=2.0, seed=1)
    hard = [s for s in picked if s.difficulty == "hard"]
    easy = [s for s in picked if s.difficulty == "easy"]
    assert len(hard) > len(easy)


def test_max_total_drops_easy_first() -> None:
    picked = stratified_sample(_pool(), min_per_bucket=2, seed=5, max_total=8)
    assert len(picked) == 8
    # 先扔 easy，hard 一条都不该少
    hard = [s for s in picked if s.difficulty == "hard"]
    assert len(hard) >= 4


def test_bucket_filter_and_version_filter() -> None:
    pool = _pool() + [_make("v2-short", "short", "easy", version="v2")]
    picked = stratified_sample(pool, buckets=["long"], seed=3)
    assert picked and all(s.bucket == "long" for s in picked)
    picked_v2 = stratified_sample(pool, agent_version="v2", min_per_bucket=1, seed=3)
    assert [s.sample_id for s in picked_v2] == ["v2-short"]
