"""生成 docs/error_analysis.md：不一致样本逐条归因。

    python scripts/error_analysis.py                    # 用默认抽样口径
    python scripts/error_analysis.py --n 60 --out docs/error_analysis.md

做的事：
    1. 复用 /eval/calibrate 同一套业务代码跑一次校准（保证数字与报告一致）；
    2. 把"人工共识标签 != judge 标签"的样本挑出来，按规则归因；
    3. 把 φ / 边际漂移 / QWK / 退化项一起写进文档 —— 因为"错在哪"和"κ 为什么低"
       是同一个问题的两面。
"""

from __future__ import annotations

import argparse
import asyncio
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from app.api.deps import build_container  # noqa: E402
from app.api.eval_router import calibrate  # noqa: E402
from app.api.schemas import CalibrateRequest  # noqa: E402
from app.core.config import get_settings  # noqa: E402
from app.services.calibration import consensus_label  # noqa: E402
from app.services.error_analysis import (  # noqa: E402
    Disagreement,
    classify_disagreement,
    render_markdown,
)
from app.store.seed import seed_demo_data  # noqa: E402


async def collect(container, n: int | None, settings) -> tuple:
    if not container.store.list_samples():
        seed_demo_data(container.store, settings.data_dir)

    report = await calibrate(CalibrateRequest(n=n), container)

    samples = {s.sample_id: s for s in container.store.list_samples()}
    scores = {
        sc.sample_id: sc
        for sc in container.store.list_judge_scores(judge_version=report.judge_version)
    }
    by_rater: dict[str, dict] = defaultdict(dict)
    for hl in container.store.list_human_labels():
        by_rater[hl.rater_id][hl.sample_id] = hl
    raters = sorted(by_rater)

    rows: list[Disagreement] = []
    unrelated = 0
    for sid, sample in sorted(samples.items()):
        sc = scores.get(sid)
        if sc is None or sc.abstained or not all(sid in by_rater[r] for r in raters):
            unrelated += 1
            continue
        consensus = consensus_label([by_rater[r][sid].label for r in raters])
        human_total = sum(by_rater[r][sid].total for r in raters) / len(raters)
        judge_label = sc.as_label(report.threshold)
        if consensus == judge_label:
            continue
        length_ratio = len(sample.agent_output) / max(1, sample.reference_len)
        category, note = classify_disagreement(
            human_label=consensus,
            judge_label=judge_label,
            human_total=human_total,
            judge_total=sc.total,
            length_ratio=length_ratio,
            threshold=report.threshold,
            length_margin=settings.length_penalty_margin,
        )
        excerpt = sample.agent_output.replace("\n", " ").replace("|", "｜")[:48]
        rows.append(
            Disagreement(
                sample_id=sid,
                bucket=sample.bucket,
                difficulty=sample.difficulty,
                agent_version=sample.agent_version,
                human_label=consensus,
                judge_label=judge_label,
                human_total=round(human_total, 1),
                judge_total=sc.total,
                length_ratio=round(length_ratio, 2),
                excerpt=excerpt,
                category=category,
                note=note,
                dimension_scores=sc.dimension_scores,
            )
        )

    marginal_dict = report.marginal.model_dump() if report.marginal else None
    ordinal_dict = (
        {
            "qwk": report.ordinal.quadratic_weighted_kappa,
            "band_edges": report.ordinal.band_edges,
            "ci": report.ordinal.kappa_ci,
        }
        if report.ordinal
        else None
    )

    markdown = render_markdown(
        rows,
        judge_version=report.judge_version,
        threshold=report.threshold,
        marginal=marginal_dict,
        ordinal=ordinal_dict,
        degenerate_notes=report.degenerate_reasons,
        unrelated=unrelated,
    )
    return report, rows, markdown


async def main() -> int:
    parser = argparse.ArgumentParser(description="generate error analysis doc")
    parser.add_argument("--n", type=int, default=None)
    parser.add_argument("--out", default="docs/error_analysis.md")
    args = parser.parse_args()

    settings = get_settings()
    container = build_container(settings)
    try:
        report, rows, markdown = await collect(container, args.n, settings)
        header = "<!-- 由 scripts/error_analysis.py 生成，不要手改；改 rubric/阈值后重跑 -->\n\n"
        out_path = ROOT / args.out
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(header + markdown, encoding="utf-8")
        print(
            f"[error-analysis] n={report.n} disagreements={len(rows)} "
            f"kappa={report.judge_vs_human_kappa} "
            f"qwk={report.ordinal.quadratic_weighted_kappa if report.ordinal else None} "
            f"-> {out_path}",
            file=sys.stderr,
        )
        return 0
    finally:
        await container.aclose()


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
