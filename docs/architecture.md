# 分层与红线（给评审 / 安全同事看的一页纸）

## 1. 这个服务在交易所的哪一层

```
[交易网关] → [撮合/风控] → [资金/下单]        ← 评测服务永不进入
      │
      ├──(只读日志 / 样本快照)──→ [AI Agent 质量评测中台]  ← 本项目
      │                               │
      │                               ├─ 调被测 Agent（HTTP，只读）
      │                               ├─ 调 Judge LLM（API，无 gold）
      │                               ├─ 双盲标注 + κ 校准 + 偏差探测
      │                               └─ 上线门禁
      │                                        ↓
      └────────────────────────────→ [审计库 / 数仓]（只追加、不可改）
```

它是**旁路质量中台**：链路上游只给它喂数据，它不给链路任何写指令。

## 2. 为什么必须旁路

- 评测流量与交易流量混在一起，任何延迟尖刺都会被算作交易故障；
- judge 调用是不可控的外部依赖（限流、超时、模型升级），不能出现在下单路径；
- 一旦评测服务有写权限，"评分错误"就会升级成"资金错误"。

## 3. 三条红线的落地位置

| 红线 | 代码位置 | 测试 |
|---|---|---|
| 只读，不写下单/资金接口 | `core/config.py` 的 `_check_agent_endpoint_readonly`、`services/agent_client.py` 的 `assert_readonly_endpoint` / `_guard` | `tests/test_redlines.py::test_readonly_endpoint_rejects_trading_paths` 等 |
| Judge 看不到参考答案 | `domain/sample.py::public_view`、`services/judge_client.py::assert_no_leakage` | `test_public_view_never_contains_gold`、`test_judge_payload_has_no_gold`、`test_leakage_guard_raises` |
| Judge 与被测 agent 不同源 | `JudgeClient.__init__` 抛 `SameFamilyJudgeError` | `test_same_family_judge_is_refused` |

另有一条 CI 级检查：`scripts/verify_readonly.py` 扫描全部 `.py` 里
`.post/.put/.patch/.delete` 的**字面量 URL**，命中交易/资金路径即失败。

## 4. 审计与可追溯

- 每个 HTTP 请求生成 `trace_id`（`X-Trace-Id` 回写响应头）；
- agent 调用、judge 打分、校准、门禁判定全部写 JSONL 审计日志（`AUDIT_LOG_PATH`）；
- 配了 `AUDIT_DB_URL` 时，样本/分数/标注/报告/门禁决策落库；
- 只追加：没有"改分数"的接口，失效靠 `judge_version` 换代 + `invalidate` 清空。

## 5. 失败模式与降级

| 场景 | 行为 |
|---|---|
| agent 连续失败 5 次 | 熔断 30s，期间直接 `CircuitOpenError`，不重试打爆下游 |
| judge 返回非 JSON | 重试 `JUDGE_MAX_RETRIES` 次，仍失败抛 502，不伪造分数 |
| 没有人工标注 | `/eval/calibrate` 返回 409，提示先做双盲标注 |
| 样本量不足 / 校准过期 | 门禁一律 `needs_human`，不降级成 `pass` |
| judge 模型或 rubric 升级 | `judge_version` 变化，历史分数失效，必须重校 |
