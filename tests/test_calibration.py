"""κ / 混淆矩阵 / per-class 指标：数值全部可手算复核。"""

from __future__ import annotations

import pytest

from app.services.calibration import (
    cohen_kappa,
    consensus_label,
    expected_agreement,
    observed_agreement,
    per_class_metrics,
    confusion_matrix,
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
    # 两边全 pass：Po=1, Pe=1 -> 按惯例记 1.0（而不是 0/0 崩掉）
    a = ["pass"] * 5
    assert cohen_kappa(a, ["pass"] * 5) == pytest.approx(1.0)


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
