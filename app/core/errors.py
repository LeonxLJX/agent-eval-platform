"""领域异常：全部显式建模，避免裸 RuntimeError 混进 API 层。"""

from __future__ import annotations


class EvalPlatformError(RuntimeError):
    """所有业务异常的基类。"""

    code = "eval_platform_error"
    http_status = 500


class ReadOnlyViolation(EvalPlatformError):
    """试图触碰交易 / 资金写链路 —— 红线违规。"""

    code = "readonly_violation"
    http_status = 500


class JudgeLeakageError(EvalPlatformError):
    """Judge 请求里出现了参考答案 —— 会导致 judge 放水，红线违规。"""

    code = "judge_leakage"
    http_status = 500


class SameFamilyJudgeError(EvalPlatformError):
    """Judge 与被测 agent 同源 —— 自我偏好偏差无法排除。"""

    code = "same_family_judge"
    http_status = 500


class JudgeResponseError(EvalPlatformError):
    """Judge 返回无法解析 / 连续失败。"""

    code = "judge_response_error"
    http_status = 502


class AgentCallError(EvalPlatformError):
    """被测 agent 调用失败（超时 / 熔断 / 5xx）。"""

    code = "agent_call_error"
    http_status = 502


class CircuitOpenError(AgentCallError):
    code = "agent_circuit_open"


class InsufficientDataError(EvalPlatformError):
    code = "insufficient_data"
    http_status = 409
