"""门禁分级：screening 永不自动放行、soft 灰区人工、hard 拦截不给特批。"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone

from app.core.config import Settings
from app.services.gate import evaluate_gate


def _gate(settings: Settings, tier: str, kappa: float, n: int = 60, **kwargs):
    return evaluate_gate(
        candidate_version="agent-v1.1",
        target_tier=tier,
        observed_kappa=kappa,
        n=n,
        settings=settings,
        **kwargs,
    )


def test_screening_thresholds(settings: Settings) -> None:
    decision = _gate(settings, "screening", 0.5)
    assert decision.decision == "needs_human"           # 过初筛但永不自动放行
    assert decision.details["screening_passed"] is True
    assert decision.required_kappa == settings.gate_kappa_screening

    blocked = _gate(settings, "screening", 0.3)
    assert blocked.decision == "block"
    assert blocked.details["screening_passed"] is False


def test_soft_gate_pass_grey_and_block(settings: Settings) -> None:
    assert _gate(settings, "soft_gate", 0.75).decision == "pass"
    grey = _gate(settings, "soft_gate", 0.55)
    assert grey.decision == "needs_human"
    assert grey.details["in_grey_zone"] is True
    assert _gate(settings, "soft_gate", 0.2).decision == "block"


def test_hard_gate_uses_ci_lower_bound(settings: Settings) -> None:
    # 核心发布看区间下界：点估计过线不算过线
    assert _gate(settings, "hard_gate", 0.85, kappa_ci=[0.82, 0.94]).decision == "pass"
    blocked = _gate(settings, "hard_gate", 0.85, kappa_ci=[0.70, 0.95])
    assert blocked.decision == "block"
    assert blocked.details["effective_lower_bound"] == 0.70

    # 没有区间就退回人工：不给"刚好过线"的运气留口子
    no_ci = _gate(settings, "hard_gate", 0.85)
    assert no_ci.decision == "needs_human"
    assert no_ci.details["blocker"] == "missing_ci"


def test_insufficient_samples_blocks_auto_pass(settings: Settings) -> None:
    decision = _gate(settings, "hard_gate", 0.95, n=10)
    assert decision.decision == "needs_human"
    assert decision.details["blocker"] == "insufficient_samples"


def test_stale_calibration(settings: Settings) -> None:
    old = (datetime.now(timezone.utc) - timedelta(days=5)).isoformat()
    decision = _gate(settings, "soft_gate", 0.9, last_calibrated_at=old)
    assert decision.decision == "needs_human"
    assert decision.details["blocker"] == "stale_calibration"


def test_judge_upgrade_invalidates_everything(settings: Settings) -> None:
    decision = _gate(settings, "soft_gate", 0.95, judge_upgraded=True)
    assert decision.decision == "needs_human"
    assert decision.details["blocker"] == "judge_upgraded"
