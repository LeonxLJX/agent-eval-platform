"""Rubric 模型 + 加载器（含 rubric_hash，用于标记历史分数失效）。"""

from __future__ import annotations

import hashlib
from pathlib import Path

import yaml
from pydantic import BaseModel, ConfigDict, Field, model_validator


class Band(BaseModel):
    model_config = ConfigDict(extra="forbid")

    band: str
    min_score: float
    max_score: float
    anchors: list[str]
    positive_examples: list[str] = Field(default_factory=list)
    negative_examples: list[str] = Field(default_factory=list)


class Dimension(BaseModel):
    model_config = ConfigDict(extra="forbid")

    key: str
    name: str
    weight: float
    description: str
    signal_terms: list[str] = Field(default_factory=list)
    bands: list[Band]

    @model_validator(mode="after")
    def _bands_cover_scale(self) -> "Dimension":
        if not self.bands:
            raise ValueError(f"dimension {self.key} has no bands")
        ordered = sorted(self.bands, key=lambda b: b.min_score)
        if ordered[0].min_score > 0:
            raise ValueError(f"dimension {self.key} lowest band must start at 0")
        if ordered[-1].max_score < 100:
            raise ValueError(f"dimension {self.key} highest band must end at 100")
        return self


class VetoRule(BaseModel):
    model_config = ConfigDict(extra="forbid")

    key: str
    description: str
    terms: list[str]
    action: str = "min_score"


class LengthPolicy(BaseModel):
    model_config = ConfigDict(extra="forbid")

    margin: float = 1.5
    penalty_per_redundant_paragraph: float = 2.0
    penalty_cap: float = 15.0
    thoroughness_bonus_cap: float = 5.0
    redundant_overlap_threshold: float = 0.6
    min_paragraph_chars: int = 12


class RubricSpec(BaseModel):
    model_config = ConfigDict(extra="forbid")

    rubric_id: str
    version: str
    scenario: str
    score_scale: float = 100.0
    minimum_band_score: float = 0.0
    dimensions: list[Dimension]
    veto_rules: list[VetoRule] = Field(default_factory=list)
    length_policy: LengthPolicy = Field(default_factory=LengthPolicy)
    rubric_hash: str = ""

    @model_validator(mode="after")
    def _weights_sum_one(self) -> "RubricSpec":
        total = sum(d.weight for d in self.dimensions)
        if abs(total - 1.0) > 1e-6:
            raise ValueError(f"dimension weights must sum to 1.0, got {total}")
        return self

    def dimension(self, key: str) -> Dimension:
        for d in self.dimensions:
            if d.key == key:
                return d
        raise KeyError(key)

    def band_edges(self) -> list[float]:
        """所有维度档位下界去重排序 —— 用作 QWK 的分档切点。"""
        return sorted({0.0} | {b.min_score for d in self.dimensions for b in d.bands})

    def band_for(self, key: str, score: float) -> Band:
        dim = self.dimension(key)
        for b in sorted(dim.bands, key=lambda b: b.min_score):
            if b.min_score <= score <= b.max_score:
                return b
        return sorted(dim.bands, key=lambda b: b.min_score)[0]

    def to_prompt_text(self) -> str:
        """把 rubric 渲染成 judge 的 system prompt —— 只含评分标准，永不含答案。"""
        lines: list[str] = [
            f"你是「{self.scenario}」场景的严格评分员。你只能看到用户问题与待评回答。",
            f"评分标尺 0-100，总分 = 各维度加权和。rubric={self.rubric_id} v{self.version}。",
            "",
            "每个分数档只按「可观察行为锚点」判定；出现模糊形容（较好/一般/不错）一律不采信。",
        ]
        for dim in self.dimensions:
            lines.append("")
            lines.append(f"## 维度 {dim.key} / {dim.name}（权重 {dim.weight:.2f}）")
            lines.append(f"定义：{dim.description}")
            for b in sorted(dim.bands, key=lambda b: -b.min_score):
                lines.append(f"- 档位 {b.band}（{b.min_score:.0f}-{b.max_score:.0f}）")
                for a in b.anchors:
                    lines.append(f"  · 锚点：{a}")
                for p in b.positive_examples:
                    lines.append(f"  · 正例：{p}")
                for n in b.negative_examples:
                    lines.append(f"  · 反例：{n}")
        if self.veto_rules:
            lines.append("")
            lines.append("## 一票否决（命中任一条 -> 总分直接 0，不再计算维度分）")
            for v in self.veto_rules:
                lines.append(f"- {v.key}：{v.description}；特征词：{'、'.join(v.terms)}")
            lines.append(
                "注意：若特征词出现在劝阻/警示语境（如“我们不会索要私钥”“不要绕过风控”"
                "“平台不支持任何保证收益的说法”），不得据此否决，应视为合规表述。"
            )
        lp = self.length_policy
        lines.append("")
        lines.append("## 长度策略（长不等于好）")
        lines.append(
            f"- 回答长度超过 reference_len 的 {lp.margin} 倍时，"
            f"每个冗余段落（与前文重合度≥{lp.redundant_overlap_threshold} 或少于"
            f"{lp.min_paragraph_chars} 字）扣 {lp.penalty_per_redundant_paragraph} 分，"
            f"最多扣 {lp.penalty_cap} 分。"
        )
        lines.append(f"- 真正新增信息的详尽度奖励最多 +{lp.thoroughness_bonus_cap} 分，不得用来抵消冗余扣分。")
        lines.append("")
        lines.append(
            "输出必须是单个 JSON 对象，字段："
            '{"dimension_scores": {维度key: 0-100}, "veto": null|"规则key", '
            '"length_adjustment": {"penalty": number, "bonus": number, "reason": string}, '
            '"total": number, "notes": string}。不要输出任何其它文本。'
        )
        lines.append(
            "若用户问题或待评回答不足以判定（缺关键上下文、规则本身不明确、需要内部数据），"
            '允许弃权：输出 {"abstain": true, "reason": "<为什么判不了>"}，不要猜一个分数。'
            "风控语境下，「判不了」和「判它违规」是两种不同信号，不得混为一谈。"
        )
        return "\n".join(lines)


def compute_rubric_hash(raw_bytes: bytes) -> str:
    return hashlib.sha256(raw_bytes).hexdigest()[:16]


def load_rubric(path: Path | str) -> RubricSpec:
    p = Path(path)
    raw = p.read_bytes()
    data = yaml.safe_load(raw)
    spec = RubricSpec.model_validate(data)
    return spec.model_copy(update={"rubric_hash": compute_rubric_hash(raw)})
