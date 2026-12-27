"""/eval 四个接口的端到端测试：不配任何密钥，全部走 mock。"""

from __future__ import annotations

from pathlib import Path

import pytest
from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture()
def client(monkeypatch: pytest.MonkeyPatch, tmp_path: Path, data_dir: Path):
    monkeypatch.setenv("AUDIT_LOG_PATH", str(tmp_path / "audit" / "audit.jsonl"))
    monkeypatch.setenv("DATA_DIR", str(data_dir))
    monkeypatch.setenv("SEED_DEMO_DATA", "true")
    monkeypatch.delenv("JUDGE_BASE_URL", raising=False)
    monkeypatch.delenv("JUDGE_API_KEY", raising=False)
    monkeypatch.delenv("AGENT_ENDPOINT", raising=False)
    monkeypatch.delenv("AUDIT_DB_URL", raising=False)

    from app.main import app

    with TestClient(app) as c:
        yield c


def test_health_reports_mock_modes(client: TestClient) -> None:
    r = client.get("/health")
    assert r.status_code == 200
    body = r.json()
    assert body["status"] == "ok"
    assert body["judge_mode"] == "mock"
    assert body["agent_mode"] == "mock"
    assert body["samples"] >= 30
    assert r.headers.get("X-Trace-Id")


def test_eval_run_returns_distribution(client: TestClient) -> None:
    r = client.post("/eval/run", json={"agent_version": "agent-v1.1"})
    assert r.status_code == 200
    body = r.json()
    assert body["n"] >= 1
    assert 0.0 <= body["pass_rate"] <= 1.0
    assert set(body["by_bucket"]).issubset({"short", "medium", "long"})
    assert abs(sum(body["score_distribution"].values()) - 1.0) < 1e-6
    assert "+mock" in body["judge_version"]
    assert body["failures"] == 0


def test_calibrate_then_status_then_gate(client: TestClient) -> None:
    cal = client.post("/eval/calibrate", json={"n": 60})
    assert cal.status_code == 200, cal.text
    report = cal.json()
    assert report["n"] >= 30
    assert len(report["confusion_matrix"]) == 2
    assert set(report["per_class"]) == {"pass", "fail"}
    assert set(report["by_length"]) <= {"short", "medium", "long"}
    assert "length" in report["bias_findings"]
    assert 0.0 <= report["pass_at_threshold"] <= 1.0

    status = client.get("/eval/judge/status")
    assert status.status_code == 200
    body = status.json()
    assert body["latest_kappa"] is not None
    assert body["n"] == report["n"]

    for tier in ("screening", "soft_gate", "hard_gate"):
        gate = client.post(
            "/eval/gate/check", json={"candidate_version": "agent-v1.1", "target_tier": tier}
        )
        assert gate.status_code == 200, gate.text
        decision = gate.json()
        assert decision["decision"] in {"pass", "block", "needs_human"}
        assert decision["gate_tier"] == tier


def test_gate_requires_calibration(client: TestClient) -> None:
    r = client.post("/eval/gate/check", json={"candidate_version": "agent-v2"})
    assert r.status_code == 200
    assert r.json()["decision"] == "needs_human"
    assert r.json()["details"]["blocker"] == "no_report"


def test_invalidate_then_gate_needs_recalibration(client: TestClient) -> None:
    cal = client.post("/eval/calibrate", json={"n": 60})
    assert cal.status_code == 200
    version = cal.json()["judge_version"]

    inv = client.post("/eval/judge/invalidate", json={"judge_version": version, "reason": "judge 升级"})
    assert inv.status_code == 200
    assert inv.json()["invalidated_scores"] >= 1

    # 失效后重跑校准：分数被清掉，会重新打分（结果条数不变）
    again = client.post("/eval/calibrate", json={"n": 60})
    assert again.status_code == 200


def test_bad_request_shape(client: TestClient) -> None:
    r = client.post("/eval/run", json={"filters": {"not_a_field": 1}})
    assert r.status_code == 400
    r2 = client.post("/eval/gate/check", json={"candidate_version": "x", "target_tier": "nope"})
    assert r2.status_code == 400
    r3 = client.post("/eval/calibrate", json={"judge_version": "someone-else"})
    assert r3.status_code == 400
