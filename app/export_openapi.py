"""把 FastAPI 生成的 OpenAPI 导出为契约文件：python -m app.export_openapi"""

from __future__ import annotations

import json
from pathlib import Path

import yaml

from app.main import app


def main() -> None:
    schema = app.openapi()
    out = Path(__file__).resolve().parent / "schemas" / "openapi.yaml"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(yaml.safe_dump(schema, allow_unicode=True, sort_keys=False), encoding="utf-8")
    print(f"openapi written: {out}")
    print(json.dumps(list(schema["paths"]), ensure_ascii=False))


if __name__ == "__main__":
    main()
