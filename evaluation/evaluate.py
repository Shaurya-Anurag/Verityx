#!/usr/bin/env python3
"""Evaluate VerityX classification predictions against a labelled JSONL file.

Each JSONL record must contain: id, expected_status, predicted_status.
Allowed labels: current, potentially_stale, contradicted, insufficient_evidence.
This evaluator reports classification metrics and abstention separately; it does
not treat an abstention as a correct verdict.
"""
from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

LABELS = (
    "current",
    "potentially_stale",
    "contradicted",
    "insufficient_evidence",
)


def load_records(path: Path) -> list[dict]:
    records = []
    for line_number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        try:
            record = json.loads(line)
        except json.JSONDecodeError as exc:
            raise ValueError(f"Invalid JSON on line {line_number}: {exc}") from exc
        missing = {"id", "expected_status", "predicted_status"} - record.keys()
        if missing:
            raise ValueError(f"Line {line_number} missing fields: {sorted(missing)}")
        for field in ("expected_status", "predicted_status"):
            if record[field] not in LABELS:
                raise ValueError(f"Line {line_number}: invalid {field}={record[field]!r}")
        records.append(record)
    if not records:
        raise ValueError("No evaluation records found.")
    return records


def evaluate(records: list[dict]) -> dict:
    confusion = {gold: Counter() for gold in LABELS}
    for row in records:
        confusion[row["expected_status"]][row["predicted_status"]] += 1

    total = len(records)
    correct = sum(confusion[label][label] for label in LABELS)
    decided = [
        row for row in records
        if row["predicted_status"] != "insufficient_evidence"
    ]
    decided_correct = sum(
        row["expected_status"] == row["predicted_status"] for row in decided
    )

    per_class = {}
    f1_values = []
    for label in LABELS:
        tp = confusion[label][label]
        fp = sum(confusion[other][label] for other in LABELS if other != label)
        fn = sum(confusion[label][other] for other in LABELS if other != label)
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        per_class[label] = {
            "support": sum(confusion[label].values()),
            "precision": precision,
            "recall": recall,
            "f1": f1,
        }
        f1_values.append(f1)

    return {
        "n": total,
        "accuracy_including_abstentions": correct / total,
        "macro_f1": sum(f1_values) / len(f1_values),
        "abstention_rate": sum(
            row["predicted_status"] == "insufficient_evidence" for row in records
        ) / total,
        "coverage": len(decided) / total,
        "accuracy_on_decided_cases": decided_correct / len(decided) if decided else None,
        "per_class": per_class,
        "confusion_matrix": {
            gold: {pred: confusion[gold][pred] for pred in LABELS}
            for gold in LABELS
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("predictions", type=Path, help="Labelled prediction JSONL")
    args = parser.parse_args()
    report = evaluate(load_records(args.predictions))
    print(json.dumps(report, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
