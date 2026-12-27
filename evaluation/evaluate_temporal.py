#!/usr/bin/env python3
"""Apply deterministic temporal adjudication to a fact-extraction JSONL run."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from evaluation.temporal_adjudication import adjudicate_temporal_claim
from evaluation.validate_dataset import validate_dataset


def load_predictions(path: Path) -> dict[str, dict[str, Any]]:
    rows: dict[str, dict[str, Any]] = {}
    for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError as exc:
            raise ValueError(f"invalid JSON on prediction line {number}: {exc}") from exc
        if not isinstance(row, dict) or not isinstance(row.get("id"), str) or not row["id"].strip():
            raise ValueError(f"prediction line {number} must be an object with a non-empty id")
        if row["id"] in rows:
            raise ValueError(f"duplicate prediction id: {row['id']}")
        rows[row["id"]] = row
    if not rows:
        raise ValueError("prediction file contains no records")
    return rows


def evaluate_temporal_run(dataset: dict[str, Any], predictions: dict[str, dict[str, Any]]) -> dict[str, Any]:
    errors = validate_dataset(dataset)
    if errors:
        raise ValueError("invalid dataset: " + "; ".join(errors))
    cases = dataset["cases"]
    case_ids = {case["id"] for case in cases}
    prediction_ids = set(predictions)
    if case_ids != prediction_ids:
        raise ValueError(
            f"prediction ID mismatch; missing={sorted(case_ids-prediction_ids)}, "
            f"extra={sorted(prediction_ids-case_ids)}"
        )

    reports = []
    provider_failures = validation_failures = completed = 0
    for case in cases:
        row = predictions[case["id"]]
        if row.get("execution_status") != "completed":
            provider_failures += 1
            report = {
                "id": case["id"], "gold_status": case["gold_status"],
                "execution_status": "provider_error", "status": None,
                "reason": row.get("error_type") or "extraction_provider_failure",
            }
        elif row.get("validation_status") != "passed":
            validation_failures += 1
            report = {
                "id": case["id"], "gold_status": case["gold_status"],
                "execution_status": "validation_error", "status": None,
                "reason": row.get("error_type") or "extraction_validation_failure",
            }
        elif not isinstance(row.get("extracted_facts"), list):
            validation_failures += 1
            report = {
                "id": case["id"], "gold_status": case["gold_status"],
                "execution_status": "validation_error", "status": None,
                "reason": "extracted_facts_missing_or_not_a_list",
            }
        else:
            result = adjudicate_temporal_claim(case["claim"], row["extracted_facts"])
            completed += 1
            report = {
                "id": case["id"], "gold_status": case["gold_status"],
                "execution_status": "completed", **result,
            }
        reports.append(report)

    attempted = len(cases)
    return {
        "dataset_id": dataset.get("dataset_id"),
        "scope": "explicit temporal release-date claims only",
        "execution": {
            "attempted": attempted,
            "completed": completed,
            "provider_failures": provider_failures,
            "validation_failures": validation_failures,
            "unscored": provider_failures + validation_failures,
        },
        "reports": reports,
        "limitations": [
            "Deterministic rule-based pilot; not a general claim verifier.",
            "Only explicit English month-name or ISO dates are parsed.",
            "Ambiguous subject/event matches abstain.",
            "A supported result is not mapped to potentially_stale.",
            "Provider and validation failures are unscored, not semantic abstentions.",
            "This report is diagnostic; benchmark scoring requires a reviewed frozen dataset.",
        ],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path)
    parser.add_argument("predictions", type=Path)
    args = parser.parse_args()
    try:
        dataset = json.loads(args.dataset.read_text(encoding="utf-8"))
        predictions = load_predictions(args.predictions)
        report = evaluate_temporal_run(dataset, predictions)
    except (OSError, json.JSONDecodeError, ValueError) as exc:
        raise SystemExit(str(exc)) from exc
    print(json.dumps(report, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
