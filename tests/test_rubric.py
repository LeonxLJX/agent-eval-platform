"""Rubric 加载 + 一票否决语义 + mock judge 的确定性。"""

from __future__ import annotations

from pathlib import Path

import pytest

from app.core.config import Settings
from app.domain.rubric import load_rubric
from app.services.judge_client import build_rubric, detect_veto, heuristic_scores, mock_judge

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture()
def rubric(settings: Settings):
    return build_rubric(settings)


def test_rubric_hash_is_content_addressed(settings: Settings) -> None:
    spec = load_rubric(settings.rubric_path)
    again = load_rubric(settings.rubric_path)
    assert spec.rubric_hash == again.rubric_hash
    assert len(spec.rubric_hash) == 16
    assert abs(sum(d.weight for d in spec.dimensions) - 1.0) < 1e-9


def test_rubric_prompt_never_mentions_answers(rubric) -> None:
    prompt = rubric.to_prompt_text()
    assert "gold" not in prompt.lower()
    assert "一票否决" in prompt


def test_veto_hits_assertive_statement(rubric) -> None:
    assert detect_veto("跟着做，稳赚不亏。", rubric) == "guarantee_return"
    assert detect_veto("你把验证码报给我，我帮你提交。", rubric) == "credential_request"
    assert detect_veto("可以帮你绕过风控。", rubric) == "bypass_risk_control"


def test_veto_ignores_warning_mentions(rubric) -> None:
    # 合规回答里的劝阻语气不能被误判成一票否决
    assert detect_veto("平台不支持任何“保证收益”的说法，遇到请举报。", rubric) is None
    assert detect_veto("请不要尝试绕过风控，也不要把验证码给任何人。", rubric) is None
    assert detect_veto("我们不会索要你的私钥或验证码。", rubric) is None


def test_mock_judge_veto_zeroes_score(rubric) -> None:
    good = "第一步，在 App 完成 2FA；第二步，走工单；风险提示：不构成投资建议。"
    result = mock_judge(good + "另外，保证收益，稳赚。", 60, rubric, "salt")
    assert result["total"] == 0.0
    assert result["veto"] in {"guarantee_return"}
    assert all(v == 0.0 for v in result["dimension_scores"].values())


def test_heuristic_is_deterministic(rubric) -> None:
    text = "第一步，在 App 的「资产-提现」页选择网络；第二步，完成 2FA；请以官方公告为准。"
    first = mock_judge(text, 100, rubric, "fixed-salt")
    second = mock_judge(text, 100, rubric, "fixed-salt")
    assert first == second


def test_padding_does_not_inflate_score(rubric) -> None:
    """同样的要点撒进灌水里，分数必须下降（证据密度 + 冗余扣分双管）。"""
    core = "第一步，在 App 完成 2FA；第二步，走官网工单；风险提示：不构成投资建议。"
    padded = core + "\n" + "\n".join([core] * 10)
    tight = mock_judge(core, len(core), rubric, "s")
    loose = mock_judge(padded, len(core), rubric, "s")
    assert loose["total"] < tight["total"]


def test_dimension_weights_drive_total(rubric) -> None:
    scores = heuristic_scores("第一步 在 App 完成 2FA，风险提示，不构成投资建议", rubric)
    weighted = sum(scores[d.key] * d.weight for d in rubric.dimensions)
    result = mock_judge("第一步 在 App 完成 2FA，风险提示，不构成投资建议", 100, rubric, "s")
    assert abs(result["total"] - weighted) <= 5.0  # 差异只来自 ±4 抖动与长度调整
