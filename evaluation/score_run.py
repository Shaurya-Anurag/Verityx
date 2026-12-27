#!/usr/bin/env python3
"""Join a frozen labelled dataset to a separate model-predictions JSONL and score it."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from evaluation.evaluate import evaluate
from evaluation.validate_dataset import validate_dataset


def load_predictions(path: Path) -> dict[str, str]:
    predictions: dict[str, str] = {}
    for line_number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError as exc:
            raise ValueError(f"Invalid prediction JSON on line {line_number}: {exc}") from exc
        if not isinstance(row, dict):
            raise ValueError(f"Prediction line {line_number} must be a JSON object.")
        case_id, status = row.get("id"), row.get("predicted_status")
        if not isinstance(case_id, str) or not case_id.strip():
            raise ValueError(f"Prediction line {line_number} has no valid id.")
        if case_id in predictions:
            raise ValueError(f"Duplicate prediction for case {case_id!r}.")
        predictions[case_id] = status
    if not predictions:
        raise ValueError("No predictions found.")
    return predictions


def join_gold_and_predictions(dataset: dict[str, Any], predictions: dict[str, str]) -> list[dict[str, str]]:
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
        predicted = predictions[case["id"]]
        rows.append({
            "id": case["id"],
            "expected_status": case["gold_status"],
            "predicted_status": predicted,
        })
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path)
    parser.add_argument("predictions", type=Path)
    args = parser.parse_args()
    dataset = json.loads(args.dataset.read_text(encoding="utf-8"))
    predictions = load_predictions(args.predictions)
    rows = join_gold_and_predictions(dataset, predictions)
    print(json.dumps(evaluate(rows), indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
