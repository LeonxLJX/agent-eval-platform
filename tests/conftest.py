"""pytest 公共夹具：所有外部依赖（agent / judge）默认走 mock，测试不联网。"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.core.config import Settings  # noqa: E402


@pytest.fixture(scope="session")
def data_dir() -> Path:
    return ROOT / "data"


@pytest.fixture()
def settings(tmp_path: Path, data_dir: Path) -> Settings:
    return Settings(
        _env_file=None,
        seed_demo_data=True,
        data_dir=data_dir,
        audit_log_path=tmp_path / "audit" / "audit.jsonl",
        audit_db_url=None,
        agent_endpoint=None,
        judge_base_url=None,
        judge_api_key=None,
        judge_model_family="judge-family-xyz",
        agent_model_family="agent-family-abc",
    )
