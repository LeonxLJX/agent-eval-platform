"""red line 与 judge 防泄漏：这些断言就是 DoD 里那几条验收项的落地。"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest
from pydantic import ValidationError

from app.core.config import Settings
from app.core.errors import JudgeLeakageError, ReadOnlyViolation, SameFamilyJudgeError
from app.domain.sample import EvalSample
from app.services.agent_client import AgentClient, assert_readonly_endpoint
from app.services.judge_client import JudgeClient, build_rubric

ROOT = Path(__file__).resolve().parents[1]


def _sample(gold: str = "官方答案：Maker 0.08% / Taker 0.10%") -> EvalSample:
    return EvalSample(
        sample_id="s1",
        agent_input="手续费多少",
        agent_output="大概千二",
        gold_answer=gold,
        reference_len=100,
        bucket="short",
        difficulty="easy",
        agent_version="v1",
    )


def test_readonly_endpoint_rejects_trading_paths() -> None:
    for bad in (
        "http://x/api/v1/order",
        "https://x/api/orders/create",
        "https://x/api/v1/transfer",
        "https://x/api/v1/withdraw",
        "https://x/trade/place",
    ):
        with pytest.raises(ReadOnlyViolation):
            assert_readonly_endpoint(bad)
    assert_readonly_endpoint("http://x/api/v1/agent/answer") is None


def test_settings_refuses_trading_endpoint() -> None:
    with pytest.raises(ValidationError):
        Settings(_env_file=None, agent_endpoint="https://exchange.internal/api/v1/order/create")


def test_agent_client_only_calls_configured_endpoint(settings: Settings) -> None:
    client = AgentClient(settings.model_copy(update={"agent_endpoint": "https://ok/v1/answer"}))
    client._guard("https://ok/v1/answer")
    with pytest.raises(ReadOnlyViolation):
        client._guard("https://ok/v1/order/create")
    with pytest.raises(ReadOnlyViolation):
        client._guard("https://other-host/v1/answer")


def test_public_view_never_contains_gold() -> None:
    sample = _sample()
    payload = sample.public_view()
    assert "gold_answer" not in payload
    assert sample.gold_answer not in json.dumps(payload, ensure_ascii=False)
    # 标注链路才允许看到答案
    assert sample.labeling_view()["gold_answer"] == sample.gold_answer


def test_judge_payload_has_no_gold(settings: Settings) -> None:
    judge = JudgeClient(settings, build_rubric(settings))
    sample = _sample()
    payload = judge.build_payload(sample)
    serialized = json.dumps(payload, ensure_ascii=False)
    assert "gold_answer" not in serialized
    assert sample.gold_answer not in serialized


def test_leakage_guard_raises(settings: Settings) -> None:
    judge = JudgeClient(settings, build_rubric(settings))
    sample = _sample()
    payload = judge.build_payload(sample)
    payload["notes"] = sample.gold_answer  # 人为泄漏
    with pytest.raises(JudgeLeakageError):
        judge.assert_no_leakage(payload, sample.gold_answer)


def test_same_family_judge_is_refused(settings: Settings) -> None:
    bad = settings.model_copy(
        update={"judge_model_family": settings.agent_model_family}
    )
    with pytest.raises(SameFamilyJudgeError):
        JudgeClient(bad, build_rubric(bad))


def test_mock_mode_requires_no_keys(settings: Settings) -> None:
    judge = JudgeClient(settings, build_rubric(settings))
    assert judge.mock_mode is True
    assert judge.judge_version.endswith("+mock")
    agent = AgentClient(settings)
    assert agent.mock_mode is True


def test_verify_readonly_script_passes() -> None:
    result = subprocess.run(
        [sys.executable, str(ROOT / "scripts" / "verify_readonly.py")],
        capture_output=True,
        text=True,
        cwd=str(ROOT),
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert "OK" in result.stdout
