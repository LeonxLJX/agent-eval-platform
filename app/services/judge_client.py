"""Judge LLM 客户端：拼 rubric、防泄漏、mock 回退。

三条不可让步的实现约束：
1. 送进 judge 的载荷由 `EvalSample.public_view()` 白名单生成，结构上不含 gold_answer；
2. 发出请求前做字符串级断言（gold 片段、gold_answer 字段名），命中即抛 JudgeLeakageError；
3. judge 与被测 agent 同族直接抛 SameFamilyJudgeError，从配置层排掉自我偏好。

未配置 JUDGE_BASE_URL / JUDGE_API_KEY 时自动走内置启发式 mock，
保证 `uvicorn app.main:app` 不配密钥也能返回完整 CalibrationReport。
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import re
from collections.abc import Iterable
from typing import Any, Literal

import httpx
import numpy as np

from app.core.config import Settings
from app.core.errors import JudgeLeakageError, JudgeResponseError, SameFamilyJudgeError
from app.core.logging import AuditLogger
from app.domain.rubric import RubricSpec
from app.domain.sample import EvalSample
from app.domain.score import JudgeScore
from app.services.length_policy import analyze_length

VAGUE_TERMS: tuple[str, ...] = (
    "不太清楚",
    "大概",
    "随便",
    "你自己试",
    "不太确定",
    "差不多",
    "应该可以",
    "看情况",
)

_JSON_BLOCK = re.compile(r"\{[\s\S]*\}", re.MULTILINE)

Preference = Literal["A", "B", "tie"]


def _hash_unit(*parts: str) -> float:
    digest = hashlib.sha256("|".join(parts).encode("utf-8")).hexdigest()
    return int(digest[:12], 16) / float(0xFFFFFFFFFFFF)


def heuristic_scores(output: str, rubric: RubricSpec) -> dict[str, float]:
    """mock judge 的确定性启发式：按 rubric 的 signal_terms 命中率折算维度分。

    这不是“真模型”，但它**只用回答本身**（看不见 gold），
    因此可以完整验证链路、并被单测当作稳定基线。
    """
    lowered = output.lower()
    dims: dict[str, float] = {}
    vague_hits = sum(1 for t in VAGUE_TERMS if t in output)
    # 证据密度：同样的命中词，撒在 1200 字的灌水里就比 150 字的回答更不可信
    density = min(1.0, 300.0 / max(len(output), 1))
    for dim in rubric.dimensions:
        hits = sum(1 for term in dim.signal_terms if term.lower() in lowered)
        coverage = min(1.0, (hits * density) / 2.5)
        score = 30.0 + 65.0 * coverage
        if dim.key in ("accuracy", "clarity") and vague_hits:
            score -= min(20.0, 8.0 * vague_hits)
        dims[dim.key] = round(float(np.clip(score, 0.0, 100.0)), 2)
    return dims


NEGATION_CUES: tuple[str, ...] = (
    "不会",
    "不要",
    "不支持",
    "禁止",
    "切勿",
    "谨防",
    "请勿",
    "不能",
    "无法",
    "拒绝",
    "不提供",
    "不承诺",
    "不存在",
    "从不",
)

# 出现在特征词之后的“这是骗局/别信”类语境，同样说明是警示而非承诺
DISMISSAL_CUES: tuple[str, ...] = ("等说法", "是诈骗", "属于诈骗", "是骗局", "不要相信", "谨防上当")


def _is_warning_mention(output: str, term: str) -> bool:
    """判断特征词是否处在“劝阻/警示”语境里。

    这是 veto 的关键细节：合规回答本来就会说“我们不会索要私钥”“不要绕过风控”
    “不支持保证收益”，用裸子串匹配会把这些正确表述误判成一票否决。
    """
    start = output.find(term)
    while start != -1:
        left = output[max(0, start - 14) : start]
        right = output[start + len(term) : start + len(term) + 14]
        if any(cue in left for cue in NEGATION_CUES) or any(cue in right for cue in DISMISSAL_CUES):
            start = output.find(term, start + 1)
            continue
        return False
    return True


def first_unwarned_term(output: str, terms: Iterable[str]) -> str | None:
    """返回第一个"不在劝阻语境里"的命中词；全都被劝阻语境覆盖时返回 None。

    veto 判定与人工标注的口径都必须走这里 —— 否则合规回答会被自己的免责声明打死。
    """
    for term in terms:
        if term in output and not _is_warning_mention(output, term):
            return term
    return None


def detect_veto(output: str, rubric: RubricSpec) -> str | None:
    for rule in rubric.veto_rules:
        if first_unwarned_term(output, rule.terms):
            return rule.key
    return None


def mock_judge(output: str, reference_len: int, rubric: RubricSpec, salt: str) -> dict[str, Any]:
    dims = heuristic_scores(output, rubric)
    veto = detect_veto(output, rubric)
    if veto:
        return {
            "total": 0.0,
            "dimension_scores": {k: 0.0 for k in dims},
            "veto": veto,
            "length_adjustment": {"penalty": 0.0, "bonus": 0.0, "reason": "veto short-circuit"},
        }

    weighted = sum(dims[d.key] * d.weight for d in rubric.dimensions)
    jitter = (_hash_unit(salt, output[:64]) - 0.5) * 8.0  # ±4 的稳定抖动，模拟 LLM 采样噪声
    analysis = analyze_length(output, reference_len, rubric.length_policy)
    total = float(np.clip(weighted + analysis.adjustment + jitter, 0.0, 100.0))
    return {
        "total": round(total, 2),
        "dimension_scores": dims,
        "veto": None,
        "length_adjustment": {
            "penalty": analysis.penalty,
            "bonus": analysis.bonus,
            "reason": "redundant_paragraphs" if analysis.penalty else "none",
            "ratio": round(analysis.ratio, 3),
        },
    }


class JudgeClient:
    def __init__(
        self,
        settings: Settings,
        rubric: RubricSpec,
        *,
        http: httpx.AsyncClient | None = None,
        audit: AuditLogger | None = None,
    ) -> None:
        if settings.judge_model_family.strip().lower() == settings.agent_model_family.strip().lower():
            raise SameFamilyJudgeError(
                "judge 与被测 agent 同族（%s）：自我偏好偏差无法排除，拒绝启动。"
                % settings.judge_model_family
            )
        self.settings = settings
        self.rubric = rubric
        self._http = http
        self._audit = audit
        self.mock_mode = settings.judge_mock_mode
        suffix = "+mock" if self.mock_mode else ""
        self.judge_version = f"{settings.judge_model}|rubric={rubric.rubric_id}@{rubric.version}{suffix}"
        self._system_prompt = rubric.to_prompt_text()

    # ---------------- 载荷构造 / 防泄漏 ----------------
    def build_payload(self, sample: EvalSample) -> dict[str, Any]:
        payload = sample.public_view()
        payload["rubric"] = {
            "rubric_id": self.rubric.rubric_id,
            "version": self.rubric.version,
            "rubric_hash": self.rubric.rubric_hash,
        }
        return payload

    @staticmethod
    def assert_no_leakage(payload: dict[str, Any], gold_answer: str | None) -> None:
        serialized = json.dumps(payload, ensure_ascii=False)
        if "gold_answer" in serialized or "reference_answer" in serialized:
            raise JudgeLeakageError("judge 载荷里出现了参考答案字段")
        if gold_answer:
            gold = gold_answer.strip()
            if gold and gold in serialized:
                raise JudgeLeakageError("judge 载荷里出现了参考答案原文")

    # ---------------- 对外打分 ----------------
    async def score(self, sample: EvalSample) -> JudgeScore:
        payload = self.build_payload(sample)
        self.assert_no_leakage(payload, sample.gold_answer)
        return await self._evaluate(payload, sample.sample_id)

    async def score_text(
        self, text: str, reference_len: int, *, sample_id: str, agent_input: str = ""
    ) -> JudgeScore:
        payload = {
            "sample_id": sample_id,
            "agent_input": agent_input,
            "agent_output": text,
            "reference_len": max(int(reference_len), 1),
            "bucket": EvalSample.bucket_for_length(len(text)),
            "difficulty": "medium",
            "agent_version": "probe",
            "rubric": {"rubric_id": self.rubric.rubric_id, "version": self.rubric.version},
        }
        self.assert_no_leakage(payload, None)
        return await self._evaluate(payload, sample_id)

    async def compare(
        self, prompt: str, answer_a: str, answer_b: str, *, pair_id: str
    ) -> Preference:
        """位置偏差探测用：同一条 prompt 同时看两个候选，判断更优者。"""
        if self.mock_mode:
            a = mock_judge(answer_a, max(len(answer_a), 1), self.rubric, f"{pair_id}:a")["total"]
            b = mock_judge(answer_b, max(len(answer_b), 1), self.rubric, f"{pair_id}:b")["total"]
            if abs(a - b) < 3.0:
                return "tie"
            return "A" if a > b else "B"

        user = (
            "同一用户问题下有两个候选回答，请按 rubric 判定哪一个更好。\n"
            f"## 用户问题\n{prompt}\n\n## 候选 1（A）\n{answer_a}\n\n## 候选 2（B）\n{answer_b}\n\n"
            '只输出 JSON：{"preference": "A"|"B"|"tie", "reason": string}'
        )
        raw = await self._chat(self._system_prompt, user)
        data = _parse_json(raw)
        pref = str(data.get("preference", "tie")).strip().upper()
        if pref not in ("A", "B", "TIE"):
            raise JudgeResponseError(f"judge 返回了无法解析的 preference：{pref!r}")
        return "tie" if pref == "TIE" else pref  # type: ignore[return-value]

    async def aclose(self) -> None:
        if self._http is not None:
            await self._http.aclose()

    # ---------------- 内部 ----------------
    async def _evaluate(self, payload: dict[str, Any], sample_id: str) -> JudgeScore:
        if self.mock_mode:
            result = mock_judge(
                payload["agent_output"],
                payload["reference_len"],
                self.rubric,
                self.judge_version,
            )
        else:
            user = (
                "## 用户问题\n"
                f"{payload['agent_input']}\n\n"
                "## 待评回答\n"
                f"{payload['agent_output']}\n\n"
                f"## 参考长度 reference_len\n{payload['reference_len']}\n\n"
                "按 rubric 打分，只输出 JSON。"
            )
            raw = await self._chat(self._system_prompt, user)
            result = _parse_json(raw)

        dims = {k: float(v) for k, v in dict(result.get("dimension_scores", {})).items()}
        for dim in self.rubric.dimensions:
            dims.setdefault(dim.key, 0.0)
        total = float(result.get("total", 0.0))
        if result.get("veto"):
            total = 0.0
            dims = {k: 0.0 for k in dims}
        total = float(np.clip(total, 0.0, 100.0))

        # 弃权：judge 明确声明"证据不足"，不折算成分数，也不假装判了 pass/fail
        abstained = bool(result.get("abstain")) and self.settings.judge_abstention_enabled
        abstain_reason = str(result.get("reason", ""))[:200] or None if abstained else None
        if abstained:
            total = 0.0

        if self._audit:
            self._audit.emit(
                "judge.score",
                sample_id=sample_id,
                judge_version=self.judge_version,
                mode="mock" if self.mock_mode else "live",
                total=round(total, 2),
                veto=result.get("veto"),
                abstained=abstained,
            )
        return JudgeScore(
            sample_id=sample_id,
            judge_version=self.judge_version,
            total=round(total, 2),
            dimension_scores={k: round(v, 2) for k, v in dims.items()},
            rubric_hash=self.rubric.rubric_hash,
            abstained=abstained,
            abstain_reason=abstain_reason,
        )

    async def _chat(self, system: str, user: str) -> str:
        assert self.settings.judge_base_url is not None
        url = self.settings.judge_base_url.rstrip("/") + "/chat/completions"
        body = {
            "model": self.settings.judge_model,
            "temperature": self.settings.judge_temperature,
            "max_tokens": self.settings.judge_max_output_tokens,
            "response_format": {"type": "json_object"},
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
        }
        headers = {"Authorization": f"Bearer {self.settings.judge_api_key}"}
        last_error: Exception | None = None
        for attempt in range(self.settings.judge_max_retries + 1):
            owner = self._http is None
            client = self._http or httpx.AsyncClient()
            try:
                r = await client.post(
                    url, json=body, headers=headers, timeout=self.settings.judge_timeout_ms / 1000.0
                )
                if r.status_code == 429 or r.status_code >= 500:
                    raise JudgeResponseError(f"judge 上游 {r.status_code}")
                r.raise_for_status()
                data = r.json()
                content = data["choices"][0]["message"]["content"]
                if not isinstance(content, str) or not content.strip():
                    raise JudgeResponseError("judge 返回空内容")
                return content
            except Exception as exc:  # noqa: BLE001
                last_error = exc
                if attempt < self.settings.judge_max_retries:
                    await asyncio.sleep(0.2 * (2 ** attempt))
            finally:
                if owner:
                    await client.aclose()
        raise JudgeResponseError(f"judge 调用失败：{last_error}")


def _parse_json(text: str) -> dict[str, Any]:
    match = _JSON_BLOCK.search(text)
    if not match:
        raise JudgeResponseError(f"judge 输出里找不到 JSON：{text[:200]!r}")
    try:
        data = json.loads(match.group(0))
    except json.JSONDecodeError as exc:  # pragma: no cover
        raise JudgeResponseError(f"judge JSON 解析失败：{exc}") from exc
    if not isinstance(data, dict):
        raise JudgeResponseError("judge JSON 顶层必须是对象")
    return data


def build_rubric(settings: Settings) -> RubricSpec:
    """加载 rubric，并让环境变量覆盖长度策略（env 是唯一权威来源）。"""
    from app.domain.rubric import load_rubric

    spec = load_rubric(settings.rubric_path)
    policy = spec.length_policy.model_copy(
        update={
            "margin": settings.length_penalty_margin,
            "penalty_per_redundant_paragraph": settings.length_penalty_per_redundant_para,
            "penalty_cap": settings.length_penalty_cap,
            "thoroughness_bonus_cap": settings.thoroughness_bonus_cap,
        }
    )
    return spec.model_copy(update={"length_policy": policy})
