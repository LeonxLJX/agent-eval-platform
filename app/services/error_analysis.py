"""错误分析：把"不一致样本"从一堆数字变成可归因的清单。

定位原则（评审要的是系统性偏差，不是个案）：
    先把分歧归到少数几类，再看每类占比；占主导的那一类才是要修的根因。
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
from typing import Any

CATEGORIES = (
    "长答虚高",          # judge 给灌水长答案更高分
    "长度惩罚过重",      # judge 因冗长把可用答案压到底
    "系统性基准偏移",    # 双方差 ≥30 分，属判定基准不同，不是边界抖动
    "阈值边界样本",      # 双方都贴阈值，人判断也会摇摆
    "judge 偏严（误杀）",
    "judge 偏松（漏放）",
)


@dataclass
class Disagreement:
    sample_id: str
    bucket: str
    difficulty: str
    agent_version: str
    human_label: str
    judge_label: str
    human_total: float
    judge_total: float
    length_ratio: float
    excerpt: str
    category: str
    note: str
    dimension_scores: dict[str, float] = field(default_factory=dict)

    @property
    def delta(self) -> float:
        return round(self.judge_total - self.human_total, 2)


def classify_disagreement(
    *,
    human_label: str,
    judge_label: str,
    human_total: float,
    judge_total: float,
    length_ratio: float,
    threshold: float = 60.0,
    length_margin: float = 1.5,
    base_rate_gap: float = 30.0,
    boundary_band: float = 7.0,
    dominant_mismatch_ratio: float = 0.15,
) -> tuple[str, str]:
    """返回 (类别, 一句话归因)。规则顺序有意为之：先解释成因，再描述方向。"""
    delta = judge_total - human_total

    if length_ratio > length_margin and delta >= dominant_mismatch_ratio * human_total:
        return "长答虚高", (
            f"长度是参考的 {length_ratio:.1f} 倍，judge 仍给 {judge_total:.1f} 分："
            "长度惩罚未压住冗余带来的信号词命中"
        )
    if length_ratio > length_margin and delta <= -dominant_mismatch_ratio * human_total:
        return "长度惩罚过重", (
            f"长度 {length_ratio:.1f} 倍被扣到 {judge_total:.1f} 分，"
            "但人工认为内容可用：惩罚项把信息密度当成噪声"
        )
    if abs(delta) >= base_rate_gap:
        direction = "高" if delta > 0 else "低"
        return "系统性基准偏移", (
            f"judge 比人工{direction} {abs(delta):.1f} 分，超出单条抖动范围，"
            "属判定基准不同（先查边际漂移，再改 rubric）"
        )
    if min(abs(human_total - threshold), abs(judge_total - threshold)) <= boundary_band:
        return "阈值边界样本", (
            f"人工 {human_total:.1f} / judge {judge_total:.1f} 都在阈值 {threshold:.0f} 附近，"
            "这类分歧靠增加标注无法消除，应改用有序一致性（QWK）评估"
        )
    if human_label == "pass" and judge_label == "fail":
        return "judge 偏严（误杀）", f"人工 pass / judge fail，差值 {delta:+.1f}"
    return "judge 偏松（漏放）", f"人工 fail / judge pass，差值 {delta:+.1f}"


def summarise(rows: list[Disagreement]) -> dict[str, Any]:
    counts = Counter(r.category for r in rows)
    return {
        "n": len(rows),
        "by_category": dict(counts),
        "direction": {
            "judge_stricter": sum(1 for r in rows if r.judge_label == "fail" and r.human_label == "pass"),
            "judge_looser": sum(1 for r in rows if r.judge_label == "pass" and r.human_label == "fail"),
        },
        "dominant": counts.most_common(1)[0][0] if counts else None,
    }


def render_markdown(
    rows: list[Disagreement],
    *,
    judge_version: str,
    threshold: float,
    marginal: dict[str, float] | None = None,
    ordinal: dict[str, float] | None = None,
    degenerate_notes: list[str] | None = None,
    unrelated: int = 0,
) -> str:
    summary = summarise(rows)
    lines: list[str] = [
        "# 错误分析（不一致样本逐条归因）",
        "",
        f"- judge: `{judge_version}`",
        f"- 判定阈值: {threshold:.0f} 分",
        f"- 不一致样本: **{summary['n']}** 条"
        f"（judge 偏严 {summary['direction']['judge_stricter']} / judge 偏松 {summary['direction']['judge_looser']}）"
        + (f"，另有 {unrelated} 条因标签缺失未纳入" if unrelated else ""),
        "",
        "> 归因是**规则化**的（先看长度比，再看分差，再看阈值距离），"
        "不是逐条人工讲故事。改 rubric 之后重跑本脚本，类别分布的变化就是修复效果的证据。",
        "",
        "## 类别分布",
        "",
        "| 类别 | 条数 | 占比 |",
        "| --- | --- | --- |",
    ]
    for cat, n in sorted(summary["by_category"].items(), key=lambda kv: -kv[1]):
        lines.append(f"| {cat} | {n} | {n / max(1, summary['n']):.0%} |")

    if summary["dominant"]:
        lines += [
            "",
            f"**占主导的根因：`{summary['dominant']}`** —— "
            "修一个根因比修十条个案有效，所以先动它。",
        ]

    if marginal:
        lines += [
            "",
            "## 边际分布（为什么 κ 会被压低）",
            "",
            "| 项 | 值 |",
            "| --- | --- |",
            f"| judge 正例率 | {marginal['judge_pos_rate']:.2%} |",
            f"| 人工正例率 | {marginal['human_pos_rate']:.2%} |",
            f"| 漂移 (judge - 人工) | {marginal['drift']:+.2%} |",
            f"| φ 系数 | {marginal['phi']} |",
            f"| Po / Pe | {marginal['observed_agreement']:.3f} / {marginal['expected_agreement']:.3f} |",
            "",
            'φ 与 κ 的差就是"边际漂移有多大"：κ 惩罚基准偏移，φ 只描述相关强度。'
            "两者拉开说明 judge 的通过尺度整体错位，而不是随机噪声。",
        ]

    if ordinal:
        lines += [
            "",
            "## 有序一致性",
            "",
            f"- quadratic weighted κ = **{ordinal.get('qwk')}**"
            f"（分档切点 {ordinal.get('band_edges')}）",
            f"- 95% CI = {ordinal.get('ci')}",
            "",
            'QWK 高而二分类 κ 低，说明分歧集中在"差半档"，不是"判反"。'
            "这类问题该调阈值/锚点，不该重训 judge。",
        ]

    if degenerate_notes:
        lines += ["", "## 无定义项（必须披露，不许报 1.0）", ""]
        lines += [f"- {n}" for n in degenerate_notes]

    lines += [
        "",
        "## 逐条清单",
        "",
        "| # | sample | bucket | 人工 | judge | Δ | 长度比 | 归因 | 说明 | 摘录 |",
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for i, row in enumerate(sorted(rows, key=lambda r: (r.category, r.sample_id)), start=1):
        lines.append(
            f"| {i} | {row.sample_id} | {row.bucket} | {row.human_label} {row.human_total:.1f} "
            f"| {row.judge_label} {row.judge_total:.1f} | {row.delta:+.1f} | {row.length_ratio:.2f} "
            f"| {row.category} | {row.note} | {row.excerpt} |"
        )
    lines.append("")
    return "\n".join(lines)
