"""跑一次完整校准（不经过 HTTP，直接调同一套业务代码）。

    python scripts/run_calibration.py                 # 默认抽样
    python scripts/run_calibration.py --n 40 --bucket long

输出：
    stdout  完整 CalibrationReport JSON
    var/reports/calibration_<judge_version>.json  归档（审计用）
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from app.api.deps import build_container  # noqa: E402
from app.api.schemas import CalibrateRequest  # noqa: E402
from app.api.eval_router import calibrate  # noqa: E402
from app.core.config import get_settings  # noqa: E402
from app.store.seed import seed_demo_data  # noqa: E402


async def main() -> int:
    parser = argparse.ArgumentParser(description="run one judge calibration")
    parser.add_argument("--n", type=int, default=None, help="抽样总量（默认取 DEFAULT_SAMPLE_SIZE）")
    parser.add_argument(
        "--bucket",
        action="append",
        choices=["short", "medium", "long"],
        help="只校准指定长度桶，可重复",
    )
    args = parser.parse_args()

    settings = get_settings()
    container = build_container(settings)
    try:
        if not container.store.list_samples():
            stats = seed_demo_data(container.store, settings.data_dir)
            container.audit.emit("script.seed_demo", **stats)

        report = await calibrate(
            CalibrateRequest(n=args.n, buckets=args.bucket or None), container
        )

        out_dir = ROOT / "var" / "reports"
        out_dir.mkdir(parents=True, exist_ok=True)
        safe_version = report.judge_version.replace("/", "_").replace("|", "_")
        out_path = out_dir / f"calibration_{safe_version}.json"
        out_path.write_text(
            json.dumps(report.model_dump(), ensure_ascii=False, indent=2), encoding="utf-8"
        )

        print(json.dumps(report.model_dump(), ensure_ascii=False, indent=2))
        print(f"\n[report] {out_path}", file=sys.stderr)
        print(
            f"[gate] κ={report.judge_vs_human_kappa} "
            f"ceiling={report.human_ceiling_kappa} n={report.n} "
            f"flagged_bias={report.bias_findings.get('overall', {}).get('flagged', [])}",
            file=sys.stderr,
        )
        return 0
    finally:
        await container.aclose()


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
