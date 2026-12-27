#!/usr/bin/env python3
"""Evaluate VerityX predictions against a labelled JSONL dataset.

Each record must contain a unique id, expected_status and predicted_status.
All four product labels are scored as a four-class task. The insufficient_evidence
class is a legitimate gold label; coverage metrics separately describe abstention.
"""
from __future__ import annotations

import argparse
import json
import random
from collections import Counter
from pathlib import Path
from typing import Any

LABELS = (
    "current",
    "potentially_stale",
    "contradicted",
    "insufficient_evidence",
)


def load_records(path: Path) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    seen_ids: set[str] = set()
    for line_number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        try:
            record = json.loads(line)
        except json.JSONDecodeError as exc:
            raise ValueError(f"Invalid JSON on line {line_number}: {exc}") from exc
        if not isinstance(record, dict):
            raise ValueError(f"Line {line_number} must contain a JSON object.")
        missing = {"id", "expected_status", "predicted_status"} - record.keys()
        if missing:
            raise ValueError(f"Line {line_number} missing fields: {sorted(missing)}")
        case_id = record["id"]
        if not isinstance(case_id, str) or not case_id.strip():
            raise ValueError(f"Line {line_number}: id must be a non-empty string.")
        if case_id in seen_ids:
            raise ValueError(f"Line {line_number}: duplicate case id {case_id!r}.")
        seen_ids.add(case_id)
        for field in ("expected_status", "predicted_status"):
            if record[field] not in LABELS:
                raise ValueError(
                    f"Line {line_number}: invalid {field}={record[field]!r}; "
                    f"expected one of {LABELS}."
                )
        records.append(record)
    if not records:
        raise ValueError("No evaluation records found.")
    return records


def evaluate(records: list[dict[str, Any]]) -> dict[str, Any]:
    if not records:
        raise ValueError("Cannot evaluate an empty record set.")

    confusion = {gold: Counter() for gold in LABELS}
    for row in records:
        if row.get("expected_status") not in LABELS or row.get("predicted_status") not in LABELS:
            raise ValueError(f"Invalid label in record {row.get('id', '<unknown>')!r}.")
        confusion[row["expected_status"]][row["predicted_status"]] += 1

    total = len(records)
    correct = sum(confusion[label][label] for label in LABELS)
    decisive = [
        row for row in records
        if row["predicted_status"] != "insufficient_evidence"
    ]
    decisive_correct = sum(
        row["expected_status"] == row["predicted_status"] for row in decisive
    )

    per_class: dict[str, dict[str, float | int]] = {}
    f1_values = []
    recalls = []
    for label in LABELS:
        tp = confusion[label][label]
        fp = sum(confusion[other][label] for other in LABELS if other != label)
        fn = sum(confusion[label][other] for other in LABELS if other != label)
        support = sum(confusion[label].values())
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        per_class[label] = {
            "support": support,
            "precision": precision,
            "recall": recall,
            "f1": f1,
        }
        f1_values.append(f1)
        if support:
            recalls.append(recall)

    abstentions = sum(
        row["predicted_status"] == "insufficient_evidence" for row in records
    )
    return {
        "n": total,
        "accuracy": correct / total,
        "macro_f1": sum(f1_values) / len(f1_values),
        "balanced_accuracy_present_classes": sum(recalls) / len(recalls) if recalls else 0.0,
        "insufficient_evidence_prediction_rate": abstentions / total,
        "decisive_coverage": len(decisive) / total,
        "accuracy_on_decisive_predictions": (
            decisive_correct / len(decisive) if decisive else None
        ),
        "per_class": per_class,
        "confusion_matrix": {
            gold: {pred: confusion[gold][pred] for pred in LABELS}
            for gold in LABELS
        },
    }


def bootstrap_confidence_intervals(
    records: list[dict[str, Any]],
    *,
    n_bootstrap: int = 2000,
    confidence: float = 0.95,
    seed: int = 20261228,
) -> dict[str, Any]:
    """Percentile bootstrap intervals resampling independent case IDs."""
    if not records:
        raise ValueError("Cannot bootstrap an empty record set.")
    if n_bootstrap < 100:
        raise ValueError("n_bootstrap must be at least 100.")
    if not 0 < confidence < 1:
        raise ValueError("confidence must be between 0 and 1.")
    rng = random.Random(seed)
    n = len(records)
    accuracy_values: list[float] = []
    macro_f1_values: list[float] = []
    for _ in range(n_bootstrap):
        sample = [records[rng.randrange(n)] for _ in range(n)]
        metrics = evaluate(sample)
        accuracy_values.append(metrics["accuracy"])
        macro_f1_values.append(metrics["macro_f1"])

    def interval(values: list[float]) -> dict[str, float]:
        ordered = sorted(values)
        alpha = (1 - confidence) / 2
        low_index = max(0, min(len(ordered) - 1, int(alpha * len(ordered))))
        high_index = max(0, min(len(ordered) - 1, int((1 - alpha) * len(ordered)) - 1))
        return {"lower": ordered[low_index], "upper": ordered[high_index]}

    return {
        "method": "percentile bootstrap over case IDs",
        "confidence": confidence,
        "replicates": n_bootstrap,
        "seed": seed,
        "accuracy": interval(accuracy_values),
        "macro_f1": interval(macro_f1_values),
        "warning": (
            "Intervals are descriptive only and unreliable for very small samples; "
            "bootstrap cannot compensate for unrepresentative or dependent cases."
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("predictions", type=Path, help="Labelled prediction JSONL")
    args = parser.parse_args()
    records = load_records(args.predictions)
    report = evaluate(records)
    report["bootstrap_confidence_intervals"] = bootstrap_confidence_intervals(records)
    print(json.dumps(report, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
