"""被测 Agent 客户端。

红线实现（不是注释，是可测断言）：
1. 只允许向 `settings.agent_endpoint` 这一个地址发 POST；
2. endpoint 路径含 order / transfer / trade / withdraw 等写链路词 -> 直接拒绝启动；
3. 运行时任何越界请求抛 ReadOnlyViolation，不会静默重试。
"""

from __future__ import annotations

import asyncio
import time
from typing import Any

import httpx
from pydantic import BaseModel, ConfigDict

from app.core.config import FORBIDDEN_AGENT_PATH_SEGMENTS, Settings
from app.core.errors import AgentCallError, CircuitOpenError, ReadOnlyViolation
from app.core.logging import AuditLogger, get_trace_id
from app.domain.sample import EvalSample


class AgentResponse(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    sample_id: str
    output: str
    latency_ms: int
    source: str  # live | mock
    trace_id: str


def assert_readonly_endpoint(url: str) -> None:
    """任何落在交易/资金写链路上的 endpoint 都视为红线违规。"""
    lowered = url.lower()
    for seg in FORBIDDEN_AGENT_PATH_SEGMENTS:
        if f"/{seg}" in lowered:
            raise ReadOnlyViolation(
                f"endpoint 命中交易/资金写链路段 '/{seg}'：{url}。"
                "评测服务只读，禁止接入下单、撤单、转账、资金接口。"
            )


class CircuitBreaker:
    """失败计数熔断：连续失败 N 次后冷却 M 秒，冷却期内直接短路。"""

    def __init__(self, fail_threshold: int = 5, cooldown_s: int = 30, clock=time.monotonic) -> None:
        self.fail_threshold = fail_threshold
        self.cooldown_s = cooldown_s
        self._clock = clock
        self._failures = 0
        self._opened_at: float | None = None

    @property
    def is_open(self) -> bool:
        if self._opened_at is None:
            return False
        if self._clock() - self._opened_at >= self.cooldown_s:
            # 半开：放一个探针过去
            self._opened_at = None
            self._failures = self.fail_threshold - 1
            return False
        return True

    def record_success(self) -> None:
        self._failures = 0
        self._opened_at = None

    def record_failure(self) -> None:
        self._failures += 1
        if self._failures >= self.fail_threshold:
            self._opened_at = self._clock()

    @property
    def failures(self) -> int:
        return self._failures


class AgentClient:
    def __init__(
        self,
        settings: Settings,
        *,
        http: httpx.AsyncClient | None = None,
        audit: AuditLogger | None = None,
        breaker: CircuitBreaker | None = None,
    ) -> None:
        self.settings = settings
        self._http = http
        self._audit = audit
        self.breaker = breaker or CircuitBreaker(
            settings.agent_circuit_fail_threshold, settings.agent_circuit_cooldown_s
        )
        if settings.agent_endpoint:
            assert_readonly_endpoint(settings.agent_endpoint)

    @property
    def mock_mode(self) -> bool:
        return self.settings.agent_mock_mode

    def _guard(self, url: str) -> None:
        configured = (self.settings.agent_endpoint or "").split("?")[0].rstrip("/")
        if not configured or url.split("?")[0].rstrip("/") != configured:
            raise ReadOnlyViolation(f"只允许调用已配置的只读 endpoint，拒绝：{url}")
        assert_readonly_endpoint(url)

    async def invoke(self, sample: EvalSample) -> AgentResponse:
        started = time.perf_counter()
        if self.mock_mode:
            resp = AgentResponse(
                sample_id=sample.sample_id,
                output=sample.agent_output,
                latency_ms=int((time.perf_counter() - started) * 1000),
                source="mock",
                trace_id=get_trace_id(),
            )
            self._log(resp, sample)
            return resp

        if self.breaker.is_open:
            raise CircuitOpenError("agent 熔断中，跳过本轮调用")

        url = self.settings.agent_endpoint
        assert url is not None
        self._guard(url)

        payload = {
            "sample_id": sample.sample_id,
            "input": sample.agent_input,
            "agent_version": sample.agent_version,
        }
        last_error: Exception | None = None
        for attempt in range(self.settings.agent_max_retries + 1):
            try:
                owner = self._http is not None
                client = self._http or httpx.AsyncClient()
                try:
                    r = await client.post(
                        url,
                        json=payload,
                        timeout=self.settings.agent_timeout_ms / 1000.0,
                    )
                finally:
                    if not owner:
                        await client.aclose()
                if r.status_code >= 500 or r.status_code == 429:
                    raise AgentCallError(f"agent 返回 {r.status_code}")
                r.raise_for_status()
                data: Any = r.json()
                output = _extract_output(data)
                self.breaker.record_success()
                resp = AgentResponse(
                    sample_id=sample.sample_id,
                    output=output,
                    latency_ms=int((time.perf_counter() - started) * 1000),
                    source="live",
                    trace_id=get_trace_id(),
                )
                self._log(resp, sample)
                return resp
            except Exception as exc:  # noqa: BLE001 - 统一进重试/熔断
                last_error = exc
                self.breaker.record_failure()
                if attempt < self.settings.agent_max_retries:
                    await asyncio.sleep(
                        self.settings.agent_backoff_ms / 1000.0 * (2 ** attempt)
                    )
        self._log(
            AgentResponse(
                sample_id=sample.sample_id,
                output="",
                latency_ms=int((time.perf_counter() - started) * 1000),
                source="error",
                trace_id=get_trace_id(),
            ),
            sample,
            error=str(last_error),
        )
        raise AgentCallError(f"agent 调用失败（已重试 {self.settings.agent_max_retries} 次）：{last_error}")

    def _log(self, resp: AgentResponse, sample: EvalSample, error: str | None = None) -> None:
        if not self._audit:
            return
        self._audit.emit(
            "agent.invoke",
            sample_id=sample.sample_id,
            agent_version=sample.agent_version,
            source=resp.source,
            latency_ms=resp.latency_ms,
            output_chars=len(resp.output),
            error=error,
        )


def _extract_output(data: Any) -> str:
    if isinstance(data, str):
        return data
    if isinstance(data, dict):
        for key in ("output", "answer", "text", "content", "response"):
            value = data.get(key)
            if isinstance(value, str) and value.strip():
                return value
            if isinstance(value, dict):
                inner = value.get("text") or value.get("content")
                if isinstance(inner, str) and inner.strip():
                    return inner
    raise AgentCallError(f"agent 响应缺少可识别的输出字段：{type(data)}")
