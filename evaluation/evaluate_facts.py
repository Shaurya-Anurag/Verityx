#!/usr/bin/env python3
"""Score extracted facts against independently annotated fact-level references.

Matching is deliberately conservative: all normalized semantic fields and the
source ID must match. Quotes are not used to award semantic credit; quote
provenance is checked separately by the extraction validator.
"""
from __future__ import annotations

import argparse
import json
import re
import unicodedata
from pathlib import Path
from typing import Any


FACT_FIELDS = ("source_id", "subject", "event_type", "predicate", "value")


def normalize_text(value: str) -> str:
    """Normalize superficial Unicode, case, whitespace and punctuation only."""
    text = unicodedata.normalize("NFKC", value).casefold()
    text = re.sub(r"[^\w]+", " ", text, flags=re.UNICODE)
    return " ".join(text.split())


def fact_key(fact: dict[str, Any]) -> tuple[str, ...]:
    if not isinstance(fact, dict):
        raise ValueError("fact must be an object")
    values = []
    for field in FACT_FIELDS:
        value = fact.get(field)
        if not isinstance(value, str) or not value.strip():
            raise ValueError(f"fact.{field} must be a non-empty string")
        values.append(normalize_text(value))
    return tuple(values)


def score_fact_sets(gold_facts: list[dict[str, Any]], predicted_facts: list[dict[str, Any]]) -> dict[str, Any]:
    """Compute one-to-one exact normalized fact matching, preserving duplicates."""
    gold_keys = [fact_key(item) for item in gold_facts]
    predicted_keys = [fact_key(item) for item in predicted_facts]
    unmatched_gold = list(gold_keys)
    true_positive = 0
    false_positive = 0
    for key in predicted_keys:
        try:
            index = unmatched_gold.index(key)
        except ValueError:
            false_positive += 1
        else:
            true_positive += 1
            unmatched_gold.pop(index)
    false_negative = len(unmatched_gold)
    precision = true_positive / (true_positive + false_positive) if true_positive + false_positive else (1.0 if not gold_keys else 0.0)
    recall = true_positive / (true_positive + false_negative) if true_positive + false_negative else (1.0 if not predicted_keys else 0.0)
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {
        "gold_facts": len(gold_keys),
        "predicted_facts": len(predicted_keys),
        "true_positive": true_positive,
        "false_positive": false_positive,
        "false_negative": false_negative,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "exact_set_match": false_positive == 0 and false_negative == 0,
    }


def evaluate_fact_run(dataset: dict[str, Any], predictions: dict[str, dict[str, Any]]) -> dict[str, Any]:
    cases = dataset.get("cases")
    if not isinstance(cases, list) or not cases:
        raise ValueError("dataset must contain non-empty cases")
    gold_ids = [case.get("id") for case in cases]
    if any(not isinstance(case_id, str) or not case_id for case_id in gold_ids):
        raise ValueError("every dataset case requires an id")
    if len(set(gold_ids)) != len(gold_ids):
        raise ValueError("dataset contains duplicate case IDs")
    missing, extra = set(gold_ids) - set(predictions), set(predictions) - set(gold_ids)
    if missing or extra:
        raise ValueError(f"prediction ID mismatch; missing={sorted(missing)}, extra={sorted(extra)}")

    totals = {key: 0 for key in ("gold_facts", "predicted_facts", "true_positive", "false_positive", "false_negative")}
    case_reports = []
    provider_failures = 0
    validation_failures = 0
    for case in cases:
        annotation = case.get("annotation", {})
        gold = annotation.get("gold_facts")
        if not isinstance(gold, list):
            raise ValueError(f"case {case['id']!r} is missing annotation.gold_facts")
        prediction = predictions[case["id"]]
        if prediction.get("execution_status") != "completed":
            provider_failures += 1
            predicted = []
            execution = "provider_error"
        elif prediction.get("validation_status") != "passed":
            validation_failures += 1
            predicted = []
            execution = "validation_failure"
        else:
            predicted = prediction.get("extracted_facts")
            if not isinstance(predicted, list):
                raise ValueError(f"case {case['id']!r} has no extracted_facts array")
            execution = "completed"
        metrics = score_fact_sets(gold, predicted)
        for key in totals:
            totals[key] += metrics[key]
        case_reports.append({"id": case["id"], "execution_status": execution, **metrics})

    tp, fp, fn = totals["true_positive"], totals["false_positive"], totals["false_negative"]
    precision = tp / (tp + fp) if tp + fp else (1.0 if totals["gold_facts"] == 0 else 0.0)
    recall = tp / (tp + fn) if tp + fn else (1.0 if totals["predicted_facts"] == 0 else 0.0)
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {
        "dataset_id": dataset.get("dataset_id"),
        "cases": len(cases),
        "execution": {
            "provider_failures": provider_failures,
            "validation_failures": validation_failures,
            "completed_and_validated": len(cases) - provider_failures - validation_failures,
        },
        "micro": {**totals, "precision": precision, "recall": recall, "f1": f1},
        "case_reports": case_reports,
        "matching_policy": "one-to-one exact match after Unicode/case/whitespace/punctuation normalization across source_id, subject, event_type, predicate, value",
        "limitations": [
            "This strict scorer does not recognize semantic synonyms or equivalent date formats.",
            "Quote provenance is validated separately and does not establish that a fact was interpreted correctly.",
            "Pilot results are diagnostic only and are not benchmark estimates.",
        ],
    }


def load_jsonl(path: Path) -> dict[str, dict[str, Any]]:
    rows = {}
    for line_number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError as exc:
            raise ValueError(f"invalid JSON on line {line_number}: {exc}") from exc
        if not isinstance(row, dict) or not isinstance(row.get("id"), str) or not row["id"]:
            raise ValueError(f"line {line_number} must be an object with a non-empty id")
        if row["id"] in rows:
            raise ValueError(f"duplicate prediction ID: {row['id']}")
        rows[row["id"]] = row
    if not rows:
        raise ValueError("prediction file is empty")
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path)
    parser.add_argument("predictions", type=Path)
    args = parser.parse_args()
    dataset = json.loads(args.dataset.read_text(encoding="utf-8"))
    predictions = load_jsonl(args.predictions)
    print(json.dumps(evaluate_fact_run(dataset, predictions), indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
