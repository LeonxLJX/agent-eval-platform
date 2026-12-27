"""κ / 混淆矩阵 / per-class 指标：数值全部可手算复核。"""

from __future__ import annotations

import numpy as np
import pytest

from app.domain.report import THREE_LABELS
from app.domain.sample import EvalSample
from app.domain.score import HumanLabel, JudgeScore
from app.services.calibration import (
    band_codes,
    build_calibration_report,
    cluster_bootstrap_ci,
    cohen_kappa,
    consensus_label,
    expected_agreement,
    observed_agreement,
    per_class_metrics,
    confusion_matrix,
    phi_coefficient,
    weighted_kappa,
)


def test_kappa_hand_computable() -> None:
    # A: 2 pass / 2 fail，B: 1 pass / 3 fail；一致 3/4 => Po=0.75
    # Pe = (2/4 * 1/4) + (2/4 * 3/4) = 0.125 + 0.375 = 0.5
    # κ = (0.75 - 0.5) / (1 - 0.5) = 0.5
    a = ["pass", "pass", "fail", "fail"]
    b = ["pass", "fail", "fail", "fail"]
    assert observed_agreement(a, b) == pytest.approx(0.75)
    assert expected_agreement(a, b) == pytest.approx(0.5)
    assert cohen_kappa(a, b) == pytest.approx(0.5)


def test_kappa_perfect_and_inverse() -> None:
    a = ["pass", "pass", "fail", "fail"]
    assert cohen_kappa(a, a) == pytest.approx(1.0)
    assert cohen_kappa(a, ["fail", "fail", "pass", "pass"]) == pytest.approx(-1.0)


def test_kappa_degenerate_all_same_label() -> None:
    # 两边全 pass：Po=1, Pe=1 → 0/0，κ 无定义。返回 None 而不是 1.0：
    # 报 1.0 等于宣称"完美一致"，而实际是"这个桶没有任何信息量"。
    a = ["pass"] * 5
    assert cohen_kappa(a, a) is None
    assert cohen_kappa(a, ["pass", "pass", "pass", "pass", "fail"]) is not None


def test_weighted_kappa_hand_computable() -> None:
    # 3 档、4 条：人工 [0,1,2,2]，judge [0,2,2,2]
    # 观察不一致 = w(1,2) = 1/4 = 0.25（另三条都在对角线上）
    # 期望不一致 = w(0,2)*(0.75) + w(1,0)*0.0625 + w(1,2)*0.1875 + w(2,0)*0.5 = 1.5
    # QWK = 1 - 0.25/1.5 = 0.8333
    assert weighted_kappa([0, 1, 2, 2], [0, 2, 2, 2], 3) == pytest.approx(0.8333, abs=1e-4)


def test_phi_coefficient_hand_computable() -> None:
    # 2x2: n11=1 n10=1 n01=0 n00=2 → φ = (1*2 - 1*0)/sqrt(2*2*1*3) = 0.5774
    a = ["pass", "pass", "fail", "fail"]
    b = ["pass", "fail", "fail", "fail"]
    assert phi_coefficient(a, b) == pytest.approx(2 / 12**0.5, rel=1e-6)
    # 三分类下 φ 无定义（不是 2x2 表）
    assert phi_coefficient(
        ["pass", "fail", "cannot_assess"], ["pass", "fail", "fail"], labels=THREE_LABELS
    ) is None


def test_band_codes_use_rubric_edges() -> None:
    edges = [0.0, 30.0, 55.0, 75.0, 90.0]
    # 74.9 仍属 [55,75) 这一档 → code 2；90 及以上是最后一档
    assert band_codes([0.0, 29.0, 55.0, 74.9, 90.0, 100.0], edges) == [0, 0, 2, 2, 4, 4]


def test_cluster_bootstrap_ci_brackets_point_estimate() -> None:
    clusters = [f"c{i % 4}" for i in range(40)]
    values = np.array([1.0 if i % 3 else 0.0 for i in range(40)])
    ci = cluster_bootstrap_ci(clusters, lambda idx: float(values[idx].mean()))
    assert ci is not None and ci[0] <= ci[1]


def test_cluster_bootstrap_needs_multiple_clusters() -> None:
    assert cluster_bootstrap_ci(["one"] * 10, lambda idx: 1.0) is None


def test_length_mismatch_raises() -> None:
    with pytest.raises(ValueError):
        cohen_kappa(["pass"], ["pass", "fail"])


def test_confusion_matrix_and_per_class() -> None:
    human = ["pass", "pass", "fail"]
    judge = ["pass", "fail", "fail"]
    # 行 = 人工，列 = judge，顺序 ("pass","fail")
    assert confusion_matrix(human, judge) == [[1, 1], [0, 1]]
    metrics = per_class_metrics(human, judge)
    assert metrics["pass"].precision == pytest.approx(1.0)
    assert metrics["pass"].recall == pytest.approx(0.5)
    assert metrics["pass"].f1 == pytest.approx(round(2 * 1.0 * 0.5 / 1.5, 4))
    assert metrics["fail"].recall == pytest.approx(1.0)


def test_consensus_label_majority_and_tie() -> None:
    assert consensus_label(["pass", "pass", "fail"]) == "pass"
    # 平票取第一位标注员（顺序固定 -> 可复现）
    assert consensus_label(["fail", "pass"]) == "fail"


# ---------------------------------------------------------------- 报告装配
def _sample(sid: str, bucket: str = "short") -> EvalSample:
    return EvalSample(
        sample_id=sid,
        agent_input="q",
        agent_output="a" * 120,
        gold_answer="g",
        reference_len=120,
        bucket=bucket,  # type: ignore[arg-type]
        difficulty="easy",
        agent_version="agent-v1.1",
    )


def _score(sid: str, total: float, abstained: bool = False) -> JudgeScore:
    return JudgeScore(
        sample_id=sid,
        judge_version="judge-test",
        total=total,
        dimension_scores={"accuracy": total},
        rubric_hash="h",
        abstained=abstained,
        abstain_reason="证据不足" if abstained else None,
    )


def _labels(pairs: list[tuple[str, str, float, str]]) -> list[HumanLabel]:
    return [HumanLabel(sample_id=s, rater_id=r, total=t, label=lab) for s, r, t, lab in pairs]  # type: ignore[arg-type]


def test_degenerate_bucket_reports_null_not_one() -> None:
    """长答桶里人工与 judge 全部 fail：Pe=1 → κ 必须置 null 并标明原因。"""
    samples = [_sample("s1"), _sample("s2"), _sample("s3", "long"), _sample("s4", "long")]
    scores = [_score("s1", 80), _score("s2", 30), _score("s3", 25), _score("s4", 20)]
    human = _labels(
        [
            ("s1", "r1", 85, "pass"),
            ("s1", "r2", 82, "pass"),
            ("s2", "r1", 30, "fail"),
            ("s2", "r2", 28, "fail"),
            ("s3", "r1", 20, "fail"),
            ("s3", "r2", 22, "fail"),
            ("s4", "r1", 18, "fail"),
            ("s4", "r2", 19, "fail"),
        ]
    )
    report = build_calibration_report(
        judge_version="judge-test",
        judge_scores=scores,
        human_labels=human,
        samples=samples,
        n_boot=200,
    )
    long_bucket = report.by_length["long"]
    assert long_bucket.kappa is None
    assert long_bucket.degenerate is True
    assert "degenerate_marginal" in (long_bucket.reason or "")
    assert any("by_length.long" in r for r in report.degenerate_reasons)
    # 短桶仍可计算
    assert report.by_length["short"].kappa is not None


def test_abstention_modes_are_not_equivalent() -> None:
    samples = [_sample(f"s{i}") for i in range(1, 5)]
    scores = [_score("s1", 0, abstained=True), _score("s2", 90), _score("s3", 20), _score("s4", 25)]
    human = _labels(
        [
            ("s1", "r1", 80, "pass"),
            ("s1", "r2", 78, "pass"),
            ("s2", "r1", 92, "pass"),
            ("s2", "r2", 90, "pass"),
            ("s3", "r1", 20, "fail"),
            ("s3", "r2", 22, "fail"),
            ("s4", "r1", 18, "fail"),
            ("s4", "r2", 19, "fail"),
        ]
    )

    excluded = build_calibration_report(
        judge_version="j", judge_scores=scores, human_labels=human,
        samples=samples, abstention_mode="exclude", n_boot=50,
    )
    assert excluded.n == 3
    assert excluded.abstention is not None
    assert excluded.abstention.coverage == pytest.approx(0.75)
    assert excluded.abstention.n_abstained == 1

    recoded = build_calibration_report(
        judge_version="j", judge_scores=scores, human_labels=human,
        samples=samples, abstention_mode="recode_fail", n_boot=50,
    )
    assert recoded.n == 4                       # 弃权被记成 fail，不丢样本
    assert recoded.judge_vs_human_kappa is not None
    assert recoded.judge_vs_human_kappa < excluded.judge_vs_human_kappa  # 惩罚更重

    # 三分类要人工也能弃权，否则 3×3 表里缺一列
    human_ca = human + _labels([("s1", "r1", 80, "cannot_assess"), ("s1", "r2", 78, "cannot_assess")])
    three = build_calibration_report(
        judge_version="j", judge_scores=scores, human_labels=human_ca,
        samples=samples, abstention_mode="three_class", n_boot=50,
    )
    assert three.labels == ["pass", "fail", "cannot_assess"]
    assert three.confusion_matrix and len(three.confusion_matrix) == 3
    assert three.abstention is not None and three.abstention.three_class_kappa is not None

