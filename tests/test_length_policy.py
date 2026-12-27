"""长度策略：1.5 倍门槛、冗余段 -2/段、封顶、详尽度奖励不能被用来抵赖。"""

from __future__ import annotations

from app.domain.rubric import LengthPolicy
from app.services.length_policy import analyze_length

POLICY = LengthPolicy(
    margin=1.5,
    penalty_per_redundant_paragraph=2.0,
    penalty_cap=15.0,
    thoroughness_bonus_cap=5.0,
    redundant_overlap_threshold=0.6,
    min_paragraph_chars=12,
)


def test_under_margin_is_free() -> None:
    out = "x" * 140
    a = analyze_length(out, 100, POLICY)
    assert a.eligible is False
    assert a.penalty == 0.0
    assert a.adjustment == 0.0


def test_redundant_paragraphs_penalised() -> None:
    para = "这一段是在解释同一个规则并且没有任何新增信息"
    out = "\n".join([para, para, para])
    a = analyze_length(out, 10, POLICY)
    assert a.eligible is True            # len/ref 远超 1.5
    assert a.redundant_paragraphs == 2   # 后两段与第一段重合度 1.0
    assert a.penalty == 4.0              # 2 段 × 2 分
    assert a.bonus == 1.0                # 仅第一段算新增信息
    assert a.adjustment == -3.0


def test_penalty_is_capped() -> None:
    para = "同一段话反复出现以灌水撑长度而且没有实质信息量"
    out = "\n".join([para] * 11)
    a = analyze_length(out, 10, POLICY)
    assert a.redundant_paragraphs == 10
    assert a.penalty == POLICY.penalty_cap  # 10*2=20 -> 封顶 15
    assert a.bonus == 1.0
    assert a.adjustment == -14.0


def test_thin_paragraphs_count_as_redundant() -> None:
    out = "\n".join(["好", "很好", "非常好"])
    a = analyze_length(out, 1, POLICY)
    assert a.redundant_paragraphs == 3
    assert a.penalty == 6.0
    assert a.bonus == 0.0


def test_bonus_never_exceeds_cap() -> None:
    paras = [
        "现货下单需要指定价格与数量，市价单则以对手价成交，两者手续费不同。",
        "提现前必须完成身份认证，地址网络必须匹配，ERC20 与 TRC20 不可混用。",
        "杠杆倍数决定仓位大小，维持保证金率决定强平距离，极端行情建议提前止损。",
        "资金费率每八小时结算一次，正负号决定多空支付方向，成本要算进持仓收益。",
        "工单提交后由人工客服核对后台记录，处理时限通常为一个工作日内回复结果。",
        "可疑账号会伪造活动页面索取凭据，官方不会索要私钥，请通过公告页核实真伪。",
    ]
    out = "\n".join(paras)
    a = analyze_length(out, 20, POLICY)
    assert a.redundant_paragraphs == 0
    assert a.bonus == POLICY.thoroughness_bonus_cap  # 6 段真正新增 -> 封顶 5
    assert a.adjustment == POLICY.thoroughness_bonus_cap
    assert a.bonus <= POLICY.thoroughness_bonus_cap
