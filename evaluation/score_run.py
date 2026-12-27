#!/usr/bin/env python3
"""Join a frozen labelled dataset to model predictions and report execution failures separately."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from evaluation.evaluate import LABELS, evaluate
from evaluation.validate_dataset import validate_dataset


def load_predictions(path: Path) -> dict[str, dict[str, Any]]:
    predictions: dict[str, dict[str, Any]] = {}
    for line_number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError as exc:
            raise ValueError(f"Invalid prediction JSON on line {line_number}: {exc}") from exc
        if not isinstance(row, dict):
            raise ValueError(f"Prediction line {line_number} must be a JSON object.")
        case_id = row.get("id")
        if not isinstance(case_id, str) or not case_id.strip():
            raise ValueError(f"Prediction line {line_number} has no valid id.")
        if case_id in predictions:
            raise ValueError(f"Duplicate prediction for case {case_id!r}.")
        # Older prediction files predate execution_status and are treated as completed.
        execution_status = row.get("execution_status", "completed")
        if execution_status not in {"completed", "provider_error"}:
            raise ValueError(
                f"Prediction line {line_number} has invalid execution_status={execution_status!r}."
            )
        if execution_status == "completed":
            status = row.get("predicted_status")
            if status not in LABELS:
                raise ValueError(
                    f"Prediction line {line_number} has invalid predicted_status={status!r}."
                )
        elif row.get("predicted_status") is not None:
            raise ValueError(
                f"Prediction line {line_number}: provider_error must not contain predicted_status."
            )
        predictions[case_id] = {**row, "execution_status": execution_status}
    if not predictions:
        raise ValueError("No predictions found.")
    return predictions


def join_gold_and_predictions(
    dataset: dict[str, Any], predictions: dict[str, dict[str, Any] | str]
) -> list[dict[str, str]]:
    errors = validate_dataset(dataset, require_reviewed=True)
    if errors:
        raise ValueError("Dataset is not eligible for final scoring: " + "; ".join(errors))
    cases = dataset["cases"]
    gold_ids = {case["id"] for case in cases}
    prediction_ids = set(predictions)
    missing = sorted(gold_ids - prediction_ids)
    extra = sorted(prediction_ids - gold_ids)
    if missing or extra:
        raise ValueError(f"Prediction ID mismatch; missing={missing}, extra={extra}")

    rows = []
    for case in cases:
        prediction = predictions[case["id"]]
        if isinstance(prediction, str):
            # Backward-compatible helper input used by older callers/tests.
            execution_status, predicted = "completed", prediction
        else:
            execution_status = prediction.get("execution_status", "completed")
            predicted = prediction.get("predicted_status")
        if execution_status == "completed":
            if predicted not in LABELS:
                raise ValueError(f"Invalid prediction for case {case['id']!r}: {predicted!r}")
            rows.append({
                "id": case["id"],
                "expected_status": case["gold_status"],
                "predicted_status": predicted,
            })
    return rows


def build_report(dataset: dict[str, Any], predictions: dict[str, dict[str, Any]]) -> dict[str, Any]:
    scored_rows = join_gold_and_predictions(dataset, predictions)
    attempted = len(predictions)
    completed = len(scored_rows)
    failed = attempted - completed
    report: dict[str, Any] = {
        "execution": {
            "attempted": attempted,
            "completed": completed,
            "provider_failures": failed,
            "provider_failure_rate": failed / attempted if attempted else 0.0,
        },
        "semantic_metrics": evaluate(scored_rows) if scored_rows else None,
    }
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path)
    parser.add_argument("predictions", type=Path)
    args = parser.parse_args()
    dataset = json.loads(args.dataset.read_text(encoding="utf-8"))
    predictions = load_predictions(args.predictions)
    print(json.dumps(build_report(dataset, predictions), indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
