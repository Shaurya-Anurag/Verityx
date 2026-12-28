#!/usr/bin/env python3
"""Paired comparison of two provenance-stamped fact-extraction runs."""
from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path
from typing import Any

REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
if str(REPOSITORY_ROOT) not in sys.path:
    sys.path.insert(0, str(REPOSITORY_ROOT))

from evaluation.dataset_manifest import dataset_sha256
from evaluation.evaluate_facts import evaluate_fact_run, score_fact_sets
from evaluation.synthetic_fact_benchmark import validate_fact_dataset


def load_fact_run(path: Path) -> tuple[dict[str, Any], dict[str, dict[str, Any]]]:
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
            raise ValueError(f"{path}: missing or duplicate case ID on line {line_number}")
        current = row.get("run_metadata")
        if not isinstance(current, dict) or current.get("schema_version") != "verityx_fact_extraction_run_v1":
            raise ValueError(f"{path}: missing or unsupported run metadata on line {line_number}")
        if metadata is None:
            metadata = current
        elif current != metadata:
            raise ValueError(f"{path}: inconsistent run metadata across rows")
        execution = row.get("execution_status")
        validation = row.get("validation_status")
        if execution not in {"completed", "provider_error"}:
            raise ValueError(f"{path}: invalid execution_status for {case_id}")
        if execution == "completed" and validation not in {"passed", "failed"}:
            raise ValueError(f"{path}: invalid validation_status for {case_id}")
        if execution == "provider_error" and validation != "not_run":
            raise ValueError(f"{path}: provider error must have validation_status=not_run")
        if execution == "completed" and validation == "passed" and not isinstance(row.get("extracted_facts"), list):
            raise ValueError(f"{path}: validated row {case_id} has no extracted_facts list")
        rows[case_id] = row
    if not rows or metadata is None:
        raise ValueError(f"{path}: no provenance-stamped run records found")
    return metadata, rows


def _run_report(dataset: dict[str, Any], rows: dict[str, dict[str, Any]]) -> dict[str, Any]:
    predictions = {
        case_id: {
            "execution_status": row["execution_status"],
            "validation_status": row["validation_status"],
            "extracted_facts": row.get("extracted_facts"),
        }
        for case_id, row in rows.items()
    }
    return evaluate_fact_run(dataset, predictions)


def _paired_bootstrap(
    differences: list[float], *, n_bootstrap: int, seed: int
) -> dict[str, Any]:
    if n_bootstrap < 100:
        raise ValueError("n_bootstrap must be at least 100")
    rng = random.Random(seed)
    n = len(differences)
    means = [
        sum(differences[rng.randrange(n)] for _ in range(n)) / n
        for _ in range(n_bootstrap)
    ]
    means.sort()
    return {
        "method": "paired percentile bootstrap over case IDs",
        "replicates": n_bootstrap,
        "seed": seed,
        "confidence": 0.95,
        "mean_f1_delta_b_minus_a_ci95": {
            "lower": means[max(0, min(n_bootstrap - 1, int(0.025 * n_bootstrap)))],
            "upper": means[max(0, min(n_bootstrap - 1, int(0.975 * n_bootstrap) - 1))],
        },
    }


def compare_fact_runs(
    dataset: dict[str, Any],
    run_a: tuple[dict[str, Any], dict[str, dict[str, Any]]],
    run_b: tuple[dict[str, Any], dict[str, dict[str, Any]]],
    *,
    n_bootstrap: int = 2000,
    seed: int = 20261228,
) -> dict[str, Any]:
    errors = validate_fact_dataset(dataset)
    if errors:
        raise ValueError("Invalid fact dataset: " + "; ".join(errors))
    digest = dataset_sha256(dataset)
    metadata_a, rows_a = run_a
    metadata_b, rows_b = run_b
    for label, metadata in (("run_a", metadata_a), ("run_b", metadata_b)):
        recorded = metadata.get("dataset", {}).get("sha256")
        if recorded != digest:
            raise ValueError(f"{label} dataset hash does not match comparison dataset")
    expected_ids = {case["id"] for case in dataset["cases"]}
    for label, rows in (("run_a", rows_a), ("run_b", rows_b)):
        if set(rows) != expected_ids:
            raise ValueError(
                f"{label} case IDs mismatch; missing={sorted(expected_ids-set(rows))}, "
                f"extra={sorted(set(rows)-expected_ids)}"
            )

    report_a = _run_report(dataset, rows_a)
    report_b = _run_report(dataset, rows_b)
    gold = {case["id"]: case["annotation"]["gold_facts"] for case in dataset["cases"]}
    paired = []
    for case_id in sorted(expected_ids):
        a, b = rows_a[case_id], rows_b[case_id]
        if (a["execution_status"], a["validation_status"]) != ("completed", "passed"):
            continue
        if (b["execution_status"], b["validation_status"]) != ("completed", "passed"):
            continue
        score_a = score_fact_sets(gold[case_id], a["extracted_facts"])
        score_b = score_fact_sets(gold[case_id], b["extracted_facts"])
        paired.append({
            "id": case_id,
            "f1_a": score_a["f1"],
            "f1_b": score_b["f1"],
            "delta_b_minus_a": score_b["f1"] - score_a["f1"],
        })

    deltas = [row["delta_b_minus_a"] for row in paired]
    wins = sum(value > 0 for value in deltas)
    losses = sum(value < 0 for value in deltas)
    ties = sum(value == 0 for value in deltas)
    paired_summary = {
        "n": len(paired),
        "wins_for_b": wins,
        "ties": ties,
        "losses_for_b": losses,
        "mean_f1_delta_b_minus_a": sum(deltas) / len(deltas) if deltas else None,
        "median_f1_delta_b_minus_a": (
            sorted(deltas)[(len(deltas) - 1) // 2] / 1
            if len(deltas) % 2
            else (sorted(deltas)[len(deltas)//2 - 1] + sorted(deltas)[len(deltas)//2]) / 2
        ) if deltas else None,
        "case_deltas": paired,
    }
    if deltas:
        paired_summary["bootstrap"] = _paired_bootstrap(
            deltas, n_bootstrap=n_bootstrap, seed=seed
        )
    else:
        paired_summary["bootstrap"] = None

    return {
        "dataset": {
            "dataset_id": dataset.get("dataset_id"),
            "version": dataset.get("version"),
            "reference_standard": dataset.get("reference_standard", "dataset_annotation"),
            "case_count": len(expected_ids),
            "sha256": digest,
        },
        "runs": [
            {"run_id": metadata_a.get("run_id"), "model": metadata_a.get("model"), "metrics": report_a},
            {"run_id": metadata_b.get("run_id"), "model": metadata_b.get("model"), "metrics": report_b},
        ],
        "paired_comparison": paired_summary,
        "limitations": [
            "Only cases completed and quote-validated in both runs enter the paired semantic comparison.",
            "Provider and validation failures remain visible in each run report and are not scored as semantic predictions.",
            "The bootstrap interval is descriptive and does not correct for synthetic template dependence or distribution shift.",
        ],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path)
    parser.add_argument("run_a", type=Path)
    parser.add_argument("run_b", type=Path)
    parser.add_argument("--bootstrap", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=20261228)
    args = parser.parse_args()
    try:
        dataset = json.loads(args.dataset.read_text(encoding="utf-8"))
        report = compare_fact_runs(
            dataset, load_fact_run(args.run_a), load_fact_run(args.run_b),
            n_bootstrap=args.bootstrap, seed=args.seed,
        )
    except (OSError, json.JSONDecodeError, ValueError) as exc:
        raise SystemExit(str(exc)) from exc
    print(json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
