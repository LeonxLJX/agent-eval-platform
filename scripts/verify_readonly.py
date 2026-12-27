"""红线静态检查：确认代码里不存在指向交易/资金写链路的 HTTP 调用。

    python scripts/verify_readonly.py

检查逻辑（可人工复核，不玩正则玄学）：
1. 扫描全部 .py，找 `.post(` / `.put(` / `.patch(` / `.delete(` 后面**字符串字面量**的 URL；
2. URL 路径命中 order / cancel / withdraw / transfer / trade / fund 等段 -> 违规；
3. 违规即 exit 1，CI 里会跑（见 .github/workflows/ci.yml）。
"""

from __future__ import annotations

import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

WRITE_CALL = re.compile(r"\.(post|put|patch|delete)\(\s*([\"'][^\"']+[\"'])")
FORBIDDEN = (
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
SKIP_DIRS = {".venv", "venv", "var", "__pycache__", ".git", "build", "dist"}


def iter_py_files() -> list[Path]:
    files: list[Path] = []
    for p in ROOT.rglob("*.py"):
        if any(part in SKIP_DIRS for part in p.parts):
            continue
        files.append(p)
    return sorted(files)


def main() -> int:
    violations: list[str] = []
    checked = 0
    for path in iter_py_files():
        text = path.read_text(encoding="utf-8", errors="ignore")
        for match in WRITE_CALL.finditer(text):
            checked += 1
            url = match.group(2).strip("\"'").lower()
            hit = [seg for seg in FORBIDDEN if f"/{seg}" in url]
            if hit:
                violations.append(f"{path.relative_to(ROOT)}: {match.group(1).upper()} {url} -> {hit}")

    print(f"[readonly] 扫描 py 文件 {len(iter_py_files())} 个，写调用字面量 {checked} 处")
    if violations:
        print("[readonly] 发现红线违规：")
        for v in violations:
            print("  -", v)
        return 1
    print("[readonly] OK：没有任何指向交易/资金写链路的写调用")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
