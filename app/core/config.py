"""全局配置：所有 endpoint / 阈值 / 模型名一律来自环境变量，零硬编码。

红线（写进注释也写进测试）：
    本服务只读调用被测 Agent，绝不携带任何下单 / 撤单 / 转账 / 资金接口地址。
"""

from __future__ import annotations

from pathlib import Path

from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

BASE_DIR = Path(__file__).resolve().parents[2]

# 出现在 agent endpoint 路径即视为“写链路”，配置直接拒绝启动
FORBIDDEN_AGENT_PATH_SEGMENTS: tuple[str, ...] = (
    "order",
    "orders",
    "cancel",
    "withdraw",
    "transfer",
    "deposit",
    "trade",
    "fund",
    "redeem",
    "position",
    "balance",
)

VALID_GATE_TIERS: tuple[str, ...] = ("screening", "soft_gate", "hard_gate")
VALID_ABSTENTION_MODES: tuple[str, ...] = ("exclude", "recode_fail", "three_class")


class Settings(BaseSettings):
    """pydantic-settings：字段名 -> 同名大写环境变量。"""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    # ---------- 运行时 ----------
    app_name: str = "agent-eval-platform"
    env: str = "local"
    log_level: str = "INFO"

    # ---------- 被测 Agent（只读） ----------
    agent_endpoint: str | None = None
    agent_timeout_ms: int = 3000
    agent_max_retries: int = 2
    agent_backoff_ms: int = 200
    agent_circuit_fail_threshold: int = 5
    agent_circuit_cooldown_s: int = 30
    agent_model_family: str = "trading-agent-family-v1"

    # ---------- Judge LLM ----------
    judge_base_url: str | None = None
    judge_api_key: str | None = None
    judge_model: str = "judge-model-v1"
    judge_model_family: str = "unrelated-judge-family-v1"
    judge_timeout_ms: int = 20000
    judge_max_retries: int = 2
    judge_temperature: float = 0.0
    judge_max_output_tokens: int = 800

    # ---------- rubric ----------
    rubric_path: Path = Field(default=BASE_DIR / "app" / "rubric" / "trading_agent.yaml")

    # ---------- 门禁 ----------
    gate_kappa_screening: float = 0.4
    gate_kappa_soft: float = 0.7
    gate_kappa_hard: float = 0.8
    gate_default_tier: str = "soft_gate"
    gate_min_samples: int = 30
    recalibration_interval_days: int = 1

    # ---------- 评分 ----------
    pass_threshold: float = 60.0
    high_score_threshold: float = 80.0

    # ---------- 弃权（CANNOT_ASSESS）----------
    judge_abstention_enabled: bool = True
    # exclude | recode_fail | three_class；三种模式数值不可比，报告里必须注明
    calibration_abstention_mode: str = "exclude"

    # ---------- 置信区间 ----------
    bootstrap_n: int = 2000
    bootstrap_seed: int = 42

    # ---------- 抽样 ----------
    min_per_bucket: int = 6
    hard_oversample_ratio: float = 2.0
    random_seed: int = 42
    default_sample_size: int = 60

    # ---------- 长度策略 ----------
    length_penalty_margin: float = 1.5
    length_penalty_per_redundant_para: float = 2.0
    length_penalty_cap: float = 15.0
    thoroughness_bonus_cap: float = 5.0

    # ---------- 偏差探测 ----------
    length_bias_diff_threshold: float = 0.15
    self_preference_win_rate_threshold: float = 0.65
    leniency_pass_rate_threshold: float = 0.25
    position_flip_rate_threshold: float = 0.3

    # ---------- 审计 ----------
    audit_db_url: str | None = None
    audit_log_path: Path = Field(default=BASE_DIR / "var" / "audit" / "audit.jsonl")
    data_dir: Path = Field(default=BASE_DIR / "data")
    seed_demo_data: bool = True

    # ---------- 并发 ----------
    run_concurrency: int = 4

    # ---------- 校验 ----------
    @field_validator("gate_default_tier")
    @classmethod
    def _check_tier(cls, v: str) -> str:
        if v not in VALID_GATE_TIERS:
            raise ValueError(f"gate_default_tier must be one of {VALID_GATE_TIERS}, got {v!r}")
        return v

    @field_validator("agent_endpoint")
    @classmethod
    def _check_agent_endpoint_readonly(cls, v: str | None) -> str | None:
        if v is None or not v.strip():
            return None
        lowered = v.lower()
        for seg in FORBIDDEN_AGENT_PATH_SEGMENTS:
            if f"/{seg}" in lowered:
                raise ValueError(
                    "AGENT_ENDPOINT 指向了交易/资金写链路（命中 '/%s'）："
                    "评测服务禁止接入下单、撤单、转账、资金接口。" % seg
                )
        return v

    @field_validator("calibration_abstention_mode")
    @classmethod
    def _check_abstention_mode(cls, v: str) -> str:
        if v not in VALID_ABSTENTION_MODES:
            raise ValueError(
                f"calibration_abstention_mode must be one of {VALID_ABSTENTION_MODES}, got {v!r}"
            )
        return v

    # ---------- 派生属性 ----------
    @property
    def judge_mock_mode(self) -> bool:
        """未配置 base_url 或 api_key 时自动降级到内置 mock，保证开箱即跑。"""
        return not (self.judge_base_url and self.judge_api_key)

    @property
    def agent_mock_mode(self) -> bool:
        return self.agent_endpoint is None

    def gate_threshold(self, tier: str) -> float:
        return {
            "screening": self.gate_kappa_screening,
            "soft_gate": self.gate_kappa_soft,
            "hard_gate": self.gate_kappa_hard,
        }[tier]


def get_settings() -> Settings:
    """无缓存的构造器（测试中可随手造不同配置）。"""
    return Settings()
