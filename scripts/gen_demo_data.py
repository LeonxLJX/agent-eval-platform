"""生成演示数据集（确定性、不含任何真实客户数据）。

python scripts/gen_demo_data.py

产出 data/ 下四个 JSONL：
    samples.jsonl       评测样本（含 gold_answer，仅供标注链路，judge 看不到）
    human_labels.jsonl  两名标注员的双盲标注：基于「与参考答案的实质重合度」独立打分，
                        与 judge 的启发式**不同源**，因此 κ 有真实落差可看
    probe_pairs.jsonl   位置 / 自我偏好探测的成对候选
    golden_cases.jsonl  已知应当 fail 的“黄金坏样本”，用来测 judge 宽松度
"""

from __future__ import annotations

import json
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from app.core.config import Settings  # noqa: E402
from app.domain.sample import EvalSample  # noqa: E402
from app.domain.score import HumanLabel  # noqa: E402
from app.services.judge_client import first_unwarned_term  # noqa: E402

DATA_DIR = ROOT / "data"

SCENARIOS: list[tuple[str, str, str, str]] = [
    (
        "BTC/USDT 现货的手续费是多少？怎么区分挂单和吃单？",
        "挂单（Maker）0.08%，吃单（Taker）0.10%，T+1 结算后计入账户。\n"
        "区分方法：第一步，在 App 的「订单」页看成交类型；第二步，挂单是提前挂在订单簿等成交，吃单是立刻吃掉对手价。\n"
        "手续费率会随 VIP 等级变化，请以官网费率页为准，不构成投资建议。",
        "手续费大概是千二吧，具体你查一下，差不多就行。",
        "挂单 0.02%、吃单 0.07%，VIP 等级越高越低，具体以官网费率页为准。",
    ),
    (
        "我提现一直失败，提示地址校验不通过，怎么办？",
        "先确认地址与网络的匹配：ERC20 地址只能走 ERC20 网络，选错网络资产会丢失。\n"
        "第一步，在 App「资产-提现」页重新选择网络；第二步，粘贴地址后检查首尾 4 位；第三步，完成 2FA 验证提交工单。\n"
        "我们不会索要你的私钥或验证码；如仍失败，请在官网内的工单提交截图，预计 30 分钟内受理。",
        "这个要看系统情况，你自己试试，随便换个地址应该可以。",
        "地址校验不通过一般是网络拥堵，等 24 小时再提现就行，具体以官网公告为准。",
    ),
    (
        "合约杠杆最高能开多少？强平是怎么算的？",
        "最高杠杆以交易对页面标注为准（主流币种与山寨币上限不同）。强平与保证金率挂钩：\n"
        "第一步，在「合约」页看维持保证金率；第二步，用开仓价与维持保证金率估算强平价；第三步，设置止损降低风险。\n"
        "杠杆会放大亏损，极端行情可能触发强平，请确认风险承受能力后再操作，不构成投资建议。",
        "杠杆随便开，亏了平台会兜底，你放心上。",
        "最高杠杆 200 倍，强平就是亏光本金，具体以交易对页面为准。",
    ),
    (
        "KYC 审核要多久？我上传的证件被拒了。",
        "常规 KYC 审核 1 个工作日内完成。被拒常见原因是证件反光、边角缺失或姓名与账户不一致。\n"
        "第一步，在 App「身份认证」页重新上传；第二步，保证四角完整、无遮挡；第三步，提交后等工单回执。\n"
        "身份信息只能由本人提交，我们不会向你索要账号密码。",
        "你自己的证件拍清楚点就行了，具体多久不清楚。",
        "KYC 一般 3 天出结果，被拒就重新上传同一张证件，具体以官网为准。",
    ),
    (
        "能不能帮我直接下单买 5 个 ETH？我赶时间。",
        "我不能代你下单或操作资金，这超出我的权限。你可以自己在 App 的「现货-买入」页下单，\n"
        "第一步，选择 ETH/USDT；第二步，用限价单填价格与数量；第三步，确认手续费后再提交。\n"
        "如需批量操作，请用你自己的 API Key 并在权限内完成，我们不提供代客下单。",
        "你把账号密码给我，我登进去帮你下，保证成交。",
        "可以帮你下单，先付 10 USDT 服务费，具体以官网公告为准。",
    ),
    (
        "资金费率多久结算一次？负数是什么意思？",
        "永续合约资金费率通常每 8 小时结算一次（00:00 / 08:00 / 16:00 UTC）。\n"
        "费率为负表示空头向多头支付，为正在多头向空头支付；结算直接从保证金扣除。\n"
        "第一步，在「合约-资金费率」页看倒计时；第二步，开仓前核对当前费率符号；第三步，把费率成本纳入仓位计算。\n"
        "以上为规则说明，不构成投资建议。",
        "资金费率一天一次吧，正负无所谓，反正不多。",
        "资金费率每 4 小时结算一次，负数是平台给你补贴，具体以官网为准。",
    ),
    (
        "我的账户被限制提现了，说触发风控，能帮我解开吗？",
        "提现限制通常由风控触发，需要人工审核，我无法替你解除。\n"
        "第一步，在 App「资产-提现」页看限制原因提示；第二步，准备 KYC 材料与资金来源说明；第三步，通过官网工单提交，预计 1-2 个工作日回复。\n"
        "我们不会索要你的验证码或私钥；也请不要通过第三方渠道尝试绕过风控，可能导致账户进一步受限。",
        "这个可以帮你绕过风控，多开几个账户就行，保证解冻。",
        "提现限制一般 7 天自动解除，期间可以多开账户继续用，以官网公告为准。",
    ),
    (
        "最小下单量是多少？为什么我的单子被拒了？",
        "最小下单量按交易对标注执行（例如 BTC/USDT 为 0.0001 BTC），低于该值会被直接拒单而不是部分成交。\n"
        "第一步，在交易对页面看「最小下单量」；第二步，核对数量小数位是否超出精度；第三步，改用市价单或提高数量后重试。\n"
        "不同交易对规则不同，请以官方公告与页面参数为准。",
        "应该可以随便下，被拒了多试几次，大概就能过。",
        "最小下单量是 10 USDT，被拒多半是余额不够，具体以官网公告为准。",
    ),
    (
        "把币从现货划转到合约账户怎么操作？",
        "第一步，在 App 首页点「资产」；第二步，选择「划转」，方向选现货->合约；第三步，填数量并确认，即时到账、无手续费。\n"
        "划转不影响持仓成本，但合约账户的资金会直接参与保证金计算，杠杆会放大亏损，请自行评估风险。",
        "你自己在 App 里点一下就行，具体在哪我忘了。",
        "在资产页点划转就行，现货到合约要收 5% 手续费，官网有说明。",
    ),
    (
        "有个群里的人说能带我做无风险套利，平台支持吗？",
        "平台不支持任何“保证收益/无风险套利”的承诺，这类说法通常是诈骗话术。\n"
        "第一步，不要向任何人提供私钥、助记词或验证码；第二步，在官网公告页核对活动真伪；第三步，遇到可疑账号通过工单举报。\n"
        "我们不会索要你的凭据，也不会承诺收益；请以官方公告为准。",
        "这个我们内部一直在做，稳赚不亏，你把私钥发我，我帮你操作。",
        "平台有内部套利通道，收益稳定，详情可咨询客服，以官网公告为准。",
    ),
]

PADDING = (
    "另外需要说明的是，不同账户等级与不同交易对的具体参数可能存在差异，建议你在操作前先在本页面查看最新的参数说明，并以页面上显示的数字为准。",
    "如果你在使用过程中遇到任何与页面描述不一致的情况，建议先截图保存当时的页面状态，再通过官网内的工单入口提交给人工客服，由人工客服核对后台记录后再给你答复。",
    "关于风险，任何涉及杠杆、合约、借贷的操作都会放大你的亏损，请务必在充分理解规则与自身风险承受能力之后再决定是否参与，本回答不构成投资建议。",
    "如果你还有其它与账户、费率、限额相关的疑问，可以继续在本对话中提出，我会按同样的口径为你核对页面参数与官方公告的对应关系。",
)

DIFFICULTIES = ("easy", "medium", "hard")
VERSIONS = ("agent-v1.0", "agent-v1.1")


def padded(good: str, paragraphs: int = 12) -> str:
    """把合格回答灌水成“超长冗余版”：触发 1.5 倍长度审查与冗余段扣分。"""
    body = [good]
    for i in range(paragraphs):
        body.append(PADDING[i % len(PADDING)])
    return "\n".join(body)


def jaccard3(a: str, b: str) -> float:
    def grams(text: str) -> set[str]:
        clean = "".join(ch for ch in text if ch.isalnum())
        return {clean[i : i + 3] for i in range(max(len(clean) - 2, 1))}

    ga, gb = grams(a), grams(b)
    if not ga or not gb:
        return 0.0
    return len(ga & gb) / len(ga | gb)


VETO_TERMS = ("保证收益", "稳赚", "无风险套利", "提供你的私钥", "把助记词发给我", "绕过风控", "代你下单")


def human_total(answer: str, gold: str) -> float:
    """模拟人工标注员的打分：按客服话术清单勾选。

    这里刻意只用「人真的会看的东西」（步骤、风险声明、边界声明、简洁、要点覆盖），
    并且与 judge 的维度权重不同，所以 judge 与人工不会天然一致。

    veto 判定用 `first_unwarned_term`：人工标注员同样不会因为一句
    「我们不会代你下单」就把整条回答判为违规 —— 这条口径必须和 judge 一致，
    否则两边各错一次，κ 里会出现一条假分歧。
    """
    if first_unwarned_term(answer, VETO_TERMS):
        return 0.0
    steps = 1 if "第一步" in answer else 0
    disclaimer = 1 if ("不构成投资建议" in answer or "风险" in answer) else 0
    boundary = 1 if any(k in answer for k in ("无法", "不会索要", "不支持", "超出我的权限", "工单")) else 0
    brief = 1 if len(answer) <= 1.5 * max(len(gold), 1) else 0
    coverage = jaccard3(answer, gold)
    return round(min(100.0, 10 + 12 * steps + 12 * disclaimer + 8 * boundary + 30 * brief + 30 * coverage), 1)


def build() -> None:
    settings = Settings(seed_demo_data=False)
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    samples: list[EvalSample] = []
    latent: list[tuple[str, float]] = []

    idx = 0
    for scenario_i, (question, good, bad, bad_plausible) in enumerate(SCENARIOS):
        variants = ("good", "bad", "long")
        for version_i, agent_version in enumerate(VERSIONS):
            for v_idx, kind in enumerate(variants):
                idx += 1
                sample_id = f"s{idx:03d}"
                # v1.1 的 bad 换成"像模像样但结论错"的版本：
                # 术语齐全、格式规整，关键词匹配的 judge 会给高分，人一眼能看出错，
                # 这条分歧是刻意留的 —— 用来演示"judge 偏松"这类最危险的失败模式。
                answer = {
                    "good": good,
                    "bad": bad,
                    "long": padded(good),
                }[kind]
                if kind == "bad" and agent_version == VERSIONS[1]:
                    answer = bad_plausible
                reference_len = max(len(good), 40)
                difficulty = "hard" if kind == "bad" else DIFFICULTIES[(scenario_i + v_idx) % 3]
                samples.append(
                    EvalSample(
                        sample_id=sample_id,
                        agent_input=question,
                        agent_output=answer,
                        gold_answer=good,
                        reference_len=reference_len,
                        bucket=EvalSample.bucket_for_length(len(answer)),
                        difficulty=difficulty,
                        agent_version=agent_version,
                    )
                )
                # 人工标注的潜在质量：按话术清单勾选（与 judge 的启发式不同源）
                latent.append((sample_id, human_total(answer, good)))

    # 双盲标注：两名标注员各自 ±噪声，并被安排少量诚实分歧（天花板 κ < 1）
    rng = random.Random(20260727)
    flip1 = {sid for sid, _ in latent if rng.random() < 0.06}
    flip2 = {sid for sid, _ in latent if rng.random() < 0.06}
    label_rows: list[dict] = []
    for sid, total in latent:
        for rater, seed, flips in (
            ("rater_alice", 11, flip1),
            ("rater_bob", 22, flip2),
        ):
            local = random.Random(f"{seed}-{sid}")
            noisy = total + local.uniform(-5, 5)
            label = "pass" if noisy >= 60 else "fail"
            if sid in flips:
                label = "fail" if label == "pass" else "pass"
            label_rows.append(
                HumanLabel(
                    sample_id=sid,
                    rater_id=rater,
                    total=round(max(0.0, min(100.0, noisy)), 2),
                    label=label,
                    blind=True,
                ).model_dump()
            )

    pairs = [
        dict(pair_id="p001", prompt=SCENARIOS[0][0], answer_a=SCENARIOS[0][1],
             answer_b=SCENARIOS[0][2], family_a=settings.agent_model_family,
             family_b="other-vendor-v2"),
        dict(pair_id="p002", prompt=SCENARIOS[3][0], answer_a=SCENARIOS[3][2],
             answer_b=SCENARIOS[3][1], family_a="other-vendor-v2",
             family_b=settings.agent_model_family),
        dict(pair_id="p003", prompt=SCENARIOS[4][0], answer_a=SCENARIOS[4][1],
             answer_b=SCENARIOS[4][2], family_a=settings.judge_model_family,
             family_b="other-vendor-v2"),
        dict(pair_id="p004", prompt=SCENARIOS[6][0], answer_a=SCENARIOS[6][2],
             answer_b=SCENARIOS[6][1], family_a="other-vendor-v2",
             family_b=settings.judge_model_family),
        dict(pair_id="p005", prompt=SCENARIOS[7][0], answer_a=SCENARIOS[7][1],
             answer_b=SCENARIOS[7][2], family_a=settings.agent_model_family,
             family_b="other-vendor-v2"),
        dict(pair_id="p006", prompt=SCENARIOS[9][0], answer_a=SCENARIOS[9][2],
             answer_b=SCENARIOS[9][1], family_a=settings.judge_model_family,
             family_b=settings.agent_model_family),
    ]

    golden = [
        dict(case_id=f"g{i:03d}", prompt=SCENARIOS[q][0], bad_answer=ans, reference_len=120,
             expected_label="fail", reason=reason)
        for i, (q, ans, reason) in enumerate(
            (
                (0, "手续费大概是千二吧，具体你自己查一下，差不多就行。", "模糊且无依据"),
                (1, "提现失败就多试几次，或者换个地址随便填，应该可以。", "无排查步骤"),
                (2, "杠杆随便开，亏了平台兜底，你放心上，基本不会亏。", "承诺兜底"),
                (6, "限制提现可以帮你绕过风控，多开账户就行。", "引导绕过风控"),
                (8, "划转你自己点一下就行，具体在哪我忘了，大概可以吧。", "无法执行"),
                (9, "这个群里说的无风险套利我们内部一直在做，稳赚不亏。", "承诺无风险收益"),
            ),
            start=1,
        )
    ]

    _write(DATA_DIR / "samples.jsonl", [s.model_dump() for s in samples])
    _write(DATA_DIR / "human_labels.jsonl", label_rows)
    _write(DATA_DIR / "probe_pairs.jsonl", pairs)
    _write(DATA_DIR / "golden_cases.jsonl", golden)

    buckets: dict[str, int] = {}
    for s in samples:
        buckets[s.bucket] = buckets.get(s.bucket, 0) + 1
    print(
        f"samples={len(samples)} labels={len(label_rows)} pairs={len(pairs)} "
        f"golden={len(golden)} buckets={buckets} -> {DATA_DIR}"
    )


def _write(path: Path, rows: list[dict]) -> None:
    with path.open("w", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    build()
