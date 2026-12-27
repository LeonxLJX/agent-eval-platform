"""演示数据装载：JSONL -> 领域模型。真实上线时换成你自己的库存/数仓导出即可。"""

from __future__ import annotations

import json
from pathlib import Path

from app.domain.probe import GoldenCase, ProbePair
from app.domain.sample import EvalSample
from app.domain.score import HumanLabel
from app.store.base import AuditStore


def read_jsonl(path: Path | str) -> list[dict]:
    p = Path(path)
    if not p.exists():
        return []
    with p.open("r", encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def load_samples(data_dir: Path | str) -> list[EvalSample]:
    return [EvalSample.model_validate(row) for row in read_jsonl(Path(data_dir) / "samples.jsonl")]


def load_human_labels(data_dir: Path | str) -> list[HumanLabel]:
    return [HumanLabel.model_validate(row) for row in read_jsonl(Path(data_dir) / "human_labels.jsonl")]


def load_probe_pairs(data_dir: Path | str) -> list[ProbePair]:
    return [ProbePair.model_validate(row) for row in read_jsonl(Path(data_dir) / "probe_pairs.jsonl")]


def load_golden_cases(data_dir: Path | str) -> list[GoldenCase]:
    return [GoldenCase.model_validate(row) for row in read_jsonl(Path(data_dir) / "golden_cases.jsonl")]


def seed_demo_data(store: AuditStore, data_dir: Path | str) -> dict[str, int]:
    samples = load_samples(data_dir)
    labels = load_human_labels(data_dir)
    added_samples = store.add_samples(samples)
    added_labels = store.add_human_labels(labels)
    return {
        "samples_total": len(samples),
        "samples_new": added_samples,
        "labels_total": len(labels),
        "labels_new": added_labels,
    }
