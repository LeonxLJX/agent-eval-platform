# 运行手册

## 首次部署

```bash
python -m venv .venv && . .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env      # 至少填 AGENT_ENDPOINT / JUDGE_BASE_URL / JUDGE_API_KEY / AUDIT_DB_URL
python -m app.export_openapi
uvicorn app.main:app --host 0.0.0.0 --port 8000
```

启动日志里会打一条 `boot` 审计事件，包含 `judge_mode=live|mock`、`judge_version`、`rubric_hash`。
先看这条确认配置生效，再看 `/health`。

## 每日校准（nightly）

```bash
0 2 * * * cd /srv/agent_eval && .venv/bin/python scripts/run_calibration.py --n 200 \
         >> var/logs/calibration.log 2>&1
```

校准结果落在 `var/reports/calibration_<judge_version>.json`，
同时写入审计库（若配置了 `AUDIT_DB_URL`）。

## judge 模型升级流程

1. 改 `.env` 的 `JUDGE_MODEL`（必要时改 `JUDGE_MODEL_FAMILY`，必须与被测 agent 不同族）；
2. 重启服务 → `judge_version` 自动变化；
3. `POST /eval/judge/invalidate {"judge_version": "<旧版本>"}` 清掉旧分数；
4. `POST /eval/calibrate` 重跑；
5. `GET /eval/judge/status` 确认 `passes_hard_gate`；
6. 再放行发布。

## 采样与样本来源

- 样本从 `data/samples.jsonl` 或审计库导入（`store.add_samples`）；
- 生产建议：从线上会话抽样（脱敏），按 `bucket/difficulty/agent_version` 打标，
  hard case（用户明确表达不满、风控拒绝、合规争议）单独过采样；
- `gold_answer` 只给标注员，禁止进 judge —— 有测试兜底。

## 常见故障

| 现象 | 先查 |
|---|---|
| `/eval/calibrate` 返回 409 | 该批样本是否有人工标注；`blind` 是否被误设 False |
| κ 异常低（<0.3） | 先看 `human_ceiling_kappa`：天花板低是标注口径问题，不是 judge 问题 |
| 门禁一直 `needs_human` | `n < GATE_MIN_SAMPLES`、校准过期、或 judge 版本与报告不一致 |
| `/eval/run` 503/502 | agent 熔断 / judge 上游限流；看审计日志里的 `agent.invoke`、`judge.score` |
| 报告里 `stale=true` | 超过 `RECALIBRATION_INTERVAL_DAYS`，重跑校准 |
