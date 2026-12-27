#!/usr/bin/env python3
"""Compare two provenance-stamped experiment runs on the same dataset snapshot."""
from __future__ import annotations

import argparse
import json
import random
import math
from pathlib import Path
from typing import Any
import sys

REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
if str(REPOSITORY_ROOT) not in sys.path:
    sys.path.insert(0, str(REPOSITORY_ROOT))

from evaluation.dataset_manifest import dataset_sha256
from evaluation.evaluate import LABELS, evaluate
from evaluation.validate_dataset import validate_dataset


def load_run(path: Path) -> tuple[dict[str, Any], dict[str, dict[str, Any]]]:
    rows: dict[str, dict[str, Any]] = {}
    metadata: dict[str, Any] | None = None
    for line_number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError as exc:
            raise ValueError(f"{path}: invalid JSON on line {line_number}: {exc}") from exc
        if not isinstance(row, dict):
            raise ValueError(f"{path}: line {line_number} must be an object")
        case_id = row.get("id")
        if not isinstance(case_id, str) or not case_id.strip() or case_id in rows:
            raise ValueError(f"{path}: missing or duplicate case id on line {line_number}")
        current = row.get("run_metadata")
        if not isinstance(current, dict) or current.get("schema_version") != "verityx_experiment_run_v1":
            raise ValueError(f"{path}: missing or unsupported run_metadata on line {line_number}")
        if metadata is None:
            metadata = current
        elif current != metadata:
            raise ValueError(f"{path}: inconsistent run metadata across records")
        status = row.get("execution_status")
        if status not in {"completed", "provider_error"}:
            raise ValueError(f"{path}: invalid execution_status for {case_id!r}")
        if status == "completed" and row.get("predicted_status") not in LABELS:
            raise ValueError(f"{path}: invalid predicted_status for {case_id!r}")
        if status == "provider_error" and row.get("predicted_status") is not None:
            raise ValueError(f"{path}: provider_error must have null predicted_status")
        rows[case_id] = row
    if not rows or metadata is None:
        raise ValueError(f"{path}: no run records found")
    return metadata, rows


def _latency_summary(rows: dict[str, dict[str, Any]]) -> dict[str, Any]:
    """Summarize observed wall-clock latency; missing values remain explicit."""
    values = []
    missing = 0
    for case_id, row in rows.items():
        value = row.get("latency_seconds")
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value < 0:
            missing += 1
            continue
        values.append(float(value))
    ordered = sorted(values)

    def percentile(p: float) -> float | None:
        if not ordered:
            return None
        # Nearest-rank percentile, with rank clamped to [1, n].
        rank = max(1, math.ceil(p * len(ordered)))
        return round(ordered[rank - 1], 6)

    return {
        "n_with_latency": len(values),
        "missing_or_invalid": missing,
        "mean_seconds": round(sum(values) / len(values), 6) if values else None,
        "median_seconds": round((ordered[(len(ordered)-1)//2] + ordered[len(ordered)//2]) / 2, 6) if ordered else None,
        "p95_seconds": percentile(0.95),
        "max_seconds": round(ordered[-1], 6) if ordered else None,
    }


def _run_summary(metadata: dict[str, Any], rows: dict[str, dict[str, Any]], gold: dict[str, str]) -> dict[str, Any]:
    completed = [
        {"id": case_id, "expected_status": gold[case_id], "predicted_status": row["predicted_status"]}
        for case_id, row in rows.items() if row["execution_status"] == "completed"
    ]
    attempted = len(rows)
    return {
        "run_id": metadata.get("run_id"),
        "condition": metadata.get("experiment", {}).get("condition"),
        "git_commit": metadata.get("git_commit"),
        "execution": {
            "attempted": attempted,
            "completed": len(completed),
            "provider_failures": attempted - len(completed),
            "provider_failure_rate": (attempted - len(completed)) / attempted,\n        },\n        "latency": _latency_summary(rows),\n        "semantic_metrics": evaluate(completed) if completed else None,
    }


def compare_runs(dataset: dict[str, Any], first: tuple[dict[str, Any], dict[str, dict[str, Any]]], second: tuple[dict[str, Any], dict[str, dict[str, Any]]], *, n_bootstrap: int = 2000, seed: int = 20261228) -> dict[str, Any]:
    errors = validate_dataset(dataset)
    if errors:
        raise ValueError("Invalid dataset: " + "; ".join(errors))
    expected_hash = dataset_sha256(dataset)
    gold = {case["id"]: case["gold_status"] for case in dataset["cases"]}
    summaries = []
    for metadata, rows in (first, second):
        recorded_hash = metadata.get("dataset", {}).get("sha256")
        if recorded_hash != expected_hash:
            raise ValueError("Run dataset hash does not match supplied dataset")
        if set(rows) != set(gold):
            raise ValueError("Run case IDs do not exactly match dataset case IDs")
        summaries.append(_run_summary(metadata, rows, gold))

    first_rows, second_rows = first[1], second[1]
    paired_ids = sorted(
        case_id for case_id in gold
        if first_rows[case_id]["execution_status"] == "completed"
        and second_rows[case_id]["execution_status"] == "completed"
    )
    if n_bootstrap < 100:
        raise ValueError("n_bootstrap must be at least 100")
    if not paired_ids:
        paired = {"n": 0, "accuracy_delta_second_minus_first": None, "bootstrap_ci_95": None}
    else:
        deltas = [
            int(second_rows[i]["predicted_status"] == gold[i])
            - int(first_rows[i]["predicted_status"] == gold[i])
            for i in paired_ids
        ]
        rng = random.Random(seed)
        samples = sorted(sum(deltas[rng.randrange(len(deltas))] for _ in deltas) / len(deltas) for _ in range(n_bootstrap))
        low = samples[int(0.025 * (n_bootstrap - 1))]
        high = samples[int(0.975 * (n_bootstrap - 1))]
        paired = {
            "n": len(paired_ids),
            "accuracy_delta_second_minus_first": sum(deltas) / len(deltas),
            "bootstrap_ci_95": {"lower": low, "upper": high},
            "warning": "Paired interval is descriptive; small samples are highly discrete and not evidence of generalization.",
        }
    return {
        "dataset": {"dataset_id": dataset.get("dataset_id"), "version": dataset.get("version"), "sha256": expected_hash, "case_count": len(gold)},
        "runs": summaries,
        "paired_comparison": paired,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path)
    parser.add_argument("run_a", type=Path)
    parser.add_argument("run_b", type=Path)
    args = parser.parse_args()
    dataset = json.loads(args.dataset.read_text(encoding="utf-8"))
    report = compare_runs(dataset, load_run(args.run_a), load_run(args.run_b))
    print(json.dumps(report, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
