# Agent Eval Platform · AI Agent 评测与 LLM-as-Judge 校准服务

一个**部署在交易所体系内、旁路运行**的质量中台：给 AI Agent 自动打分，同时**校准打分器（Judge）本身**，并把"judge 靠不靠得住"翻译成上线门禁的 **放行 / 拦截 / 需人工**。

- 被测 Agent 通过 HTTP 调用（**只读**，不碰下单/资金主链路）
- Judge 通过 LLM API 调用（**看不到参考答案**，只看 rubric）
- 双盲人工标注 + Cohen's κ 校准 + 四类偏差探测 + 分级门禁
- 无密钥也能跑：自动降级到内置 mock，`uvicorn app.main:app` 直接出完整报告

```
交易网关 → 撮合/风控 → 资金/下单        ← 评测服务永不进入这条链路
            │
            └──(只读日志/快照)──→  AI Agent 质量评测中台（本项目）
                                     ├─ agent_client  调被测 Agent（超时/重试/熔断）
                                     ├─ judge_client  调 Judge LLM（rubric + 防泄漏）
                                     ├─ calibration   κ / 混淆矩阵 / per-class / 分桶
                                     ├─ bias_probe    长度 / 位置 / 自我偏好 / 宽松度
                                     └─ gate          分级门禁 + 重校周期
                                              ↓
                                     审计库 / 数仓（只追加、不可篡改）
```

三条红线，全部有代码级断言和测试兜底：

1. `agent_client` 只允许 POST 到 `AGENT_ENDPOINT` 这一个地址；路径命中 `order/transfer/withdraw/trade/...` 直接拒绝启动（`tests/test_redlines.py`）；
2. 送进 judge 的载荷由 `EvalSample.public_view()` **字段级白名单**生成，发出前再做字符串级断言，出现 gold 即抛 `JudgeLeakageError`；
3. judge 与被测 agent 同族直接抛 `SameFamilyJudgeError`，从配置层排掉自我偏好。

---

## 快速开始（不需要任何密钥）

```bash
python -m venv .venv && . .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt

python scripts/gen_demo_data.py                   # 生成 data/*.jsonl 演示集（确定性）
pytest -q                                         # 51 项测试
python scripts/run_calibration.py                 # 跑一次完整校准，打印 CalibrationReport

uvicorn app.main:app --reload                     # http://127.0.0.1:8000/docs
```

四个接口（详见 `app/schemas/openapi.yaml`）：

```bash
curl -s -X POST localhost:8000/eval/run      -H 'content-type: application/json' \
     -d '{"agent_version":"agent-v1.1"}'                 # 跑一批评测
curl -s -X POST localhost:8000/eval/calibrate -H 'content-type: application/json' \
     -d '{"n":60}'                                       # judge 校准
curl -s localhost:8000/eval/judge/status                 # judge 现在能不能信
curl -s -X POST localhost:8000/eval/gate/check -H 'content-type: application/json' \
     -d '{"candidate_version":"agent-v1.1","target_tier":"hard_gate"}'
```

| 方法 | 路径 | 用途 | 关键返回 |
|---|---|---|---|
| POST | `/eval/run` | 跑一批评测 | 通过率、分桶分数分布、judge 版本、失败明细 |
| POST | `/eval/calibrate` | judge 校准（双盲 + 分层抽样 + κ + 偏差探测） | `CalibrationReport` |
| GET | `/eval/judge/status` | judge 现在能不能信 | 版本、最近 κ、是否过 hard gate、是否过期 |
| POST | `/eval/gate/check` | 候选版本门禁 | `GateDecision` |
| POST | `/eval/judge/invalidate` | judge 升级后让该版本分数失效 | 失效条数 |

---

## 目录结构

```
agent_eval_platform/
├── app/
│   ├── main.py                  # FastAPI 入口：lifespan 装配 + trace_id 中间件 + 统一错误体
│   ├── api/
│   │   ├── eval_router.py       # /eval/run /calibrate /judge/status /gate/check
│   │   ├── deps.py              # 进程内单例容器（api / 脚本 / 测试共用）
│   │   └── schemas.py           # 请求模型
│   ├── core/
│   │   ├── config.py            # pydantic-settings：endpoint / 阈值 / 模型名全来自 env
│   │   ├── logging.py           # trace_id + JSONL 审计日志（只追加）
│   │   └── errors.py            # 红线/泄漏/同源/上游失败等显式异常
│   ├── domain/                  # 纯业务模型（pydantic v2）
│   │   ├── sample.py            # EvalSample + public_view 白名单
│   │   ├── score.py             # JudgeScore / HumanLabel（blind 强制 True）
│   │   ├── report.py            # CalibrationReport / GateDecision / JudgeStatus
│   │   ├── rubric.py            # RubricSpec + 渲染 system prompt + rubric_hash
│   │   └── probe.py             # ProbePair / GoldenCase
│   ├── services/
│   │   ├── agent_client.py      # httpx + 重试 + 熔断 + 只读断言
│   │   ├── judge_client.py      # rubric 拼装 + 防泄漏 + mock 回退 + 对比打分
│   │   ├── length_policy.py     # 冗余段落扣分 / 详尽度奖励封顶
│   │   ├── sampling.py          # (bucket, difficulty, version) 分层抽样
│   │   ├── calibration.py       # κ / 混淆矩阵 / per-class P,R,F1 / 分桶
│   │   ├── bias_probe.py        # 四类偏差探测（含统计检验）
│   │   └── gate.py              # 分级门禁 + 前置条件
│   ├── rubric/trading_agent.yaml# 行为锚点 + 正反例 + 一票否决 + 长度策略
│   ├── store/                   # base 接口 / memory / sqlalchemy / seed / factory
│   └── schemas/openapi.yaml     # 导出契约（python -m app.export_openapi）
├── data/                        # 演示数据集（60 样本 / 2 标注员 / 6 probe 对 / 6 golden）
├── scripts/
│   ├── gen_demo_data.py         # 确定性造演示数据
│   ├── run_calibration.py       # 不走 HTTP，直接调同一套业务代码
│   └── verify_readonly.py       # 红线静态检查（CI 会跑）
├── tests/                       # 51 项，外部调用全 mock
└── .env.example
```

---

## 核心算法（都能手算复核）

**Cohen's κ**：`κ = (Po - Pe) / (1 - Pe)`，`Po` 一致率，`Pe = Σ_c p_真(c)·p_判(c)`。
先算**两名标注员之间的 κ** 作为天花板 `human_ceiling_kappa`，judge 的目标是逼近它，不是 1.0。
`Pe = 1` 的退化情形显式处理（全同标签记 1.0），不让 0/0 混进结果。

**分层抽样**：按 `(bucket, difficulty, agent_version)` 分桶，每桶 ≥ `MIN_PER_BUCKET`；
`difficulty=hard` 的桶目标量 ×`HARD_OVERSAMPLE_RATIO`；固定 `RANDOM_SEED`，
桶内用 `random.Random(seed)` 抽样、输出按 `sample_id` 排序 —— 重跑结果逐字节可 diff。
`max_total` 裁剪时先扔 easy、再 medium、最后才动 hard。

**长度策略**（`length_policy.py` + `length_policy` 段）：回答长度 > `reference_len × 1.5` 后，
每个冗余段落（与前序段落 3-gram 重合度 ≥ 0.6，或短于 12 字无信息）扣 2 分，
扣分上限 15；"详尽度奖励"只奖励真正新增信息的段落、封顶 +5，**不能用来抵消冗余扣分**。

**四类偏差探测**（统计结论都带原始数字）：

| 探测 | 做法 | 判定 |
|---|---|---|
| length | 长桶 vs 短桶「高分占比」两比例 z 检验 | `|diff| ≥ 阈值` 且 `|z| > 1.645`，并给出方向（over/under-scored） |
| position | 候选 A/B 对调重打，比较两次结论是否翻转 | 翻转率 ≥ 阈值 |
| self-preference | 配置层断言 judge 与 agent 不同族；再用同族/异族混排对测胜率 | 胜率 > 阈值且 `Binomial(n, 0.5)` 上尾 p < 0.05，且 n ≥ 5 |
| leniency | 已知应 fail 的黄金坏样本，看 judge 通过率 | 通过率 > 阈值 |

**门禁分级**（阈值全部来自 env）：

| tier | 用途 | 规则 |
|---|---|---|
| `screening` | 初筛 | κ≥0.4 → `needs_human`（初筛永不自动放行）；否则 `block` |
| `soft_gate` | 非核心 | κ≥0.7 → `pass`；0.4≤κ<0.7 → `needs_human`（灰区，可人工决策并留痕）；否则 `block` |
| `hard_gate` | 核心发布 | κ≥0.8 → `pass`；否则 `block`（不接受人工特批绕过） |

前置条件任一不满足即 `needs_human`：样本量 < `GATE_MIN_SAMPLES`、
距上次校准 > `RECALIBRATION_INTERVAL_DAYS`、judge 模型或 rubric 升级。

**失效策略**：`judge_version` 由「模型名 + rubric_id@version（+mock）」组成，
rubric 改一个字，`rubric_hash` 就变、`judge_version` 就变、历史分数自动失效
（`POST /eval/judge/invalidate` 会清空该版本分数，报告保留但不可用于门禁）。

---

## 本次 mock 实测结果（可复现）

`python scripts/run_calibration.py`，60 条样本、2 名标注员、judge 与 agent 不同族：

| 指标 | 数值 | 读法 |
|---|---|---|
| `n` | 60 | 满足 `GATE_MIN_SAMPLES=30` |
| `human_ceiling_kappa` | **0.7447** | 两名标注员之间的一致度天花板 |
| `judge_vs_human_kappa` | **0.5565** | judge 距天花板差 0.188 → 只够初筛/灰区，核心发布应拦 |
| `agreement_rate` | 0.8167 | 表面一致率很高，但 κ 低 → 边际分布偏斜，不能只看一致率 |
| `confusion_matrix` | `[[12, 5], [6, 37]]` | 行=人工、列=judge；judge 漏放 5、误杀 6 |
| `by_length.short` | κ 0.4416 / n 40 / 高分占比 0.05 | 短答桶里 judge 与人工分歧最大 |
| `by_length.long` | κ 1.0 / n 20 / 高分占比 0.0 | 长答桶判断一致（都被判 fail，灌水答案确实该 fail） |
| `pass_at_threshold` | 0.30 | judge 通过率 30%，人工 72% → judge 明显偏严 |
| `bias_findings.overall` | `flagged: []` | 本次四类偏差均未触发 |

**怎么读这份结果**：mock judge 是一个刻意的启发式占位实现（只用回答自身的
rubric 信号词与长度结构），它的 κ 落在灰区是**预期行为**，正好演示门禁的价值：
`hard_gate` 会 `block`，`soft_gate` 会 `needs_human`。
换成真实 LLM judge 后重跑，κ 通常落在 0.65–0.85；若仍然低，说明该改 rubric 锚点或换 judge。

---

## 接入你自己的 Agent 与 Judge

复制 `.env.example` 为 `.env` 后改三件事：

```ini
AGENT_ENDPOINT=http://your-agent.internal/v1/invoke   # 只读问答端点
JUDGE_BASE_URL=https://api.your-judge.com/v1          # OpenAI 兼容 /chat/completions
JUDGE_API_KEY=sk-...
JUDGE_MODEL=judge-model-v1
JUDGE_MODEL_FAMILY=unrelated-family   # 必须 ≠ AGENT_MODEL_FAMILY
AUDIT_DB_URL=postgresql+psycopg://user:pass@host:5432/eval_audit   # 留空则用内存存储
```

被测 agent 的响应按以下任一字段识别（`_extract_output`）：`output` / `answer` / `text` /
`content` / `response`。judge 侧要求 OpenAI 兼容返回，模型必须输出单 JSON
（含 `dimension_scores` / `total` / `veto` / `length_adjustment`），解析失败会重试，重试耗尽抛 502。

**接入节奏建议**：
1. 先用 `AGENT_ENDPOINT` + `JUDGE_*` 都留空跑通 mock（确认骨架、报告、门禁都对）；
2. 只接 agent、judge 继续 mock，跑 `/eval/run` 验证数据面；
3. 接真 judge，先跑 `/eval/calibrate` 看 κ，再决定用哪个 tier 的门禁；
4. 把 `/eval/calibrate` 挂到 nightly cron（`RECALIBRATION_INTERVAL_DAYS=1`），
   judge 模型升级时先 `/eval/judge/invalidate` 再重校。

## 人工标注怎么做

`HumanLabel` 的 `blind` 字段**强制 True**（传 False 直接校验失败）。
标注流程走 `EvalSample.labeling_view()`（含 gold），judge 永远只看 `public_view()`。
双人标注 → 先看 `human_ceiling_kappa`，天花板低于 0.6 说明标注口径本身要返工，
此时任何 judge κ 都不可信。

## 已知短板（诚实列出）

- **mock judge 不等于质量**：它是确定性启发式，只用于验证链路，不能作为真实评测结论；
- `per_class` 目前是二分类（pass/fail），多档 rubric（S/A/B/C/D）的分档 κ 还没做（加权 κ 需要有序 κ）；
- 审计存储的 SQL 实现没做迁移脚本（`create_all` 直接建表），生产要换成 Alembic；
- 位置偏差用的是"整对调换"，没有做多候选（≥3）的 pairwise 全排列；
- 没有前端；报告是 JSON，可视化留给数仓/看板。

## 自检（DoD）

```bash
pytest -q                          # 51 passed
python scripts/verify_readonly.py  # OK：没有任何指向交易/资金写链路的写调用
python -m app.export_openapi       # 契约导出
```

## License

MIT
