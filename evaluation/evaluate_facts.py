#!/usr/bin/env python3
"""Score extracted facts against independently annotated fact-level references."""
from __future__ import annotations
import argparse, json, re, unicodedata, sys
from pathlib import Path
from typing import Any

REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
if str(REPOSITORY_ROOT) not in sys.path:
    sys.path.insert(0, str(REPOSITORY_ROOT))

FACT_FIELDS = ("source_id", "subject", "event_type", "predicate", "value")

def normalize_text(value: str) -> str:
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
    """One-to-one exact normalized matching; semantic synonyms are not guessed."""
    gold_keys = [fact_key(item) for item in gold_facts]
    predicted_keys = [fact_key(item) for item in predicted_facts]
    unmatched = list(gold_keys)
    tp = fp = 0
    for key in predicted_keys:
        try:
            index = unmatched.index(key)
        except ValueError:
            fp += 1
        else:
            tp += 1
            unmatched.pop(index)
    fn = len(unmatched)
    precision = tp / (tp + fp) if tp + fp else (1.0 if not gold_keys else 0.0)
    recall = tp / (tp + fn) if tp + fn else (1.0 if not predicted_keys else 0.0)
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {"gold_facts":len(gold_keys),"predicted_facts":len(predicted_keys),
            "true_positive":tp,"false_positive":fp,"false_negative":fn,
            "precision":precision,"recall":recall,"f1":f1,
            "exact_set_match":fp == 0 and fn == 0}

def evaluate_fact_run(dataset: dict[str, Any], predictions: dict[str, dict[str, Any]]) -> dict[str, Any]:
    cases = dataset.get("cases")
    if not isinstance(cases, list) or not cases:
        raise ValueError("dataset must contain non-empty cases")
    ids = [case.get("id") for case in cases]
    if any(not isinstance(x, str) or not x for x in ids) or len(set(ids)) != len(ids):
        raise ValueError("dataset case IDs must be non-empty and unique")
    missing, extra = set(ids)-set(predictions), set(predictions)-set(ids)
    if missing or extra:
        raise ValueError(f"prediction ID mismatch; missing={sorted(missing)}, extra={sorted(extra)}")
    totals = {k:0 for k in ("gold_facts","predicted_facts","true_positive","false_positive","false_negative")}
    reports, provider_failures, validation_failures = [], 0, 0
    scored_case_metrics = []
    for case in cases:
        gold = case.get("annotation", {}).get("gold_facts")
        if not isinstance(gold, list):
            raise ValueError(f"case {case['id']!r} is missing annotation.gold_facts")
        pred = predictions[case["id"]]
        if pred.get("execution_status") != "completed":
            provider_failures += 1
            reports.append({"id":case["id"],"execution_status":"provider_error","scored":False})
            continue
        if pred.get("validation_status") != "passed":
            validation_failures += 1
            reports.append({"id":case["id"],"execution_status":"validation_failure","scored":False})
            continue
        facts = pred.get("extracted_facts")
        if not isinstance(facts, list):
            raise ValueError(f"case {case['id']!r} has no extracted_facts array")
        metrics = score_fact_sets(gold, facts)
        for key in totals: totals[key] += metrics[key]
        scored_case_metrics.append(metrics)
        reports.append({"id":case["id"],"execution_status":"completed","scored":True,**metrics})
    tp,fp,fn = totals["true_positive"],totals["false_positive"],totals["false_negative"]
    precision = tp/(tp+fp) if tp+fp else (1.0 if totals["gold_facts"] == 0 else 0.0)
    recall = tp/(tp+fn) if tp+fn else (1.0 if totals["predicted_facts"] == 0 else 0.0)
    f1 = 2*precision*recall/(precision+recall) if precision+recall else 0.0
    return {
        "dataset_id":dataset.get("dataset_id"),"cases":len(cases),
        "execution":{"provider_failures":provider_failures,"validation_failures":validation_failures,
                     "completed_and_validated":len(cases)-provider_failures-validation_failures,
                     "unscored":provider_failures+validation_failures},
        "micro":{**totals,"precision":precision,"recall":recall,"f1":f1},
        "macro": {
            "scored_cases": len(scored_case_metrics),
            "precision": sum(item["precision"] for item in scored_case_metrics) / len(scored_case_metrics) if scored_case_metrics else None,
            "recall": sum(item["recall"] for item in scored_case_metrics) / len(scored_case_metrics) if scored_case_metrics else None,
            "f1": sum(item["f1"] for item in scored_case_metrics) / len(scored_case_metrics) if scored_case_metrics else None,
            "aggregation": "unweighted mean of per-case precision, recall, and F1; unscored failures excluded",
        },
        "case_reports":reports,
        "matching_policy":"one-to-one exact match after Unicode/case/whitespace/punctuation normalization across source_id, subject, event_type, predicate, value",
        "limitations":["Semantic synonyms and equivalent date formats are not inferred.",
                       "Quote provenance is checked separately and does not prove semantic correctness.",
                       "Pilot results are diagnostic only, not benchmark estimates."]
    }


def bootstrap_fact_confidence_intervals(
    report: dict[str, Any], *, n_bootstrap: int = 2000,
    confidence: float = 0.95, seed: int = 20261228,
) -> dict[str, Any] | None:
    """Descriptive case-level bootstrap intervals; unscored executions are excluded."""
    import random

    if n_bootstrap < 100:
        raise ValueError("n_bootstrap must be at least 100")
    if not 0 < confidence < 1:
        raise ValueError("confidence must be between 0 and 1")
    scored = [row for row in report.get("case_reports", []) if row.get("scored")]
    if not scored:
        return None

    rng = random.Random(seed)
    micro_f1_values = []
    macro_f1_values = []
    for _ in range(n_bootstrap):
        sample = [scored[rng.randrange(len(scored))] for _ in scored]
        tp = sum(row["true_positive"] for row in sample)
        fp = sum(row["false_positive"] for row in sample)
        fn = sum(row["false_negative"] for row in sample)
        precision = tp / (tp + fp) if tp + fp else (1.0 if tp + fp + fn == 0 else 0.0)
        recall = tp / (tp + fn) if tp + fn else (1.0 if tp + fp + fn == 0 else 0.0)
        micro_f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        micro_f1_values.append(micro_f1)
        macro_f1_values.append(sum(row["f1"] for row in sample) / len(sample))

    def interval(values: list[float]) -> dict[str, float]:
        ordered = sorted(values)
        alpha = (1 - confidence) / 2
        low = max(0, min(len(ordered) - 1, int(alpha * len(ordered))))
        high = max(0, min(len(ordered) - 1, int((1 - alpha) * len(ordered)) - 1))
        return {"lower": ordered[low], "upper": ordered[high]}

    return {
        "method": "percentile bootstrap over scored case IDs",
        "scored_cases": len(scored),
        "replicates": n_bootstrap,
        "confidence": confidence,
        "seed": seed,
        "micro_f1": interval(micro_f1_values),
        "macro_f1": interval(macro_f1_values),
        "warning": "Descriptive only; intervals are unreliable for small or template-dependent samples and exclude unscored provider/validation failures.",
    }

def load_jsonl(path: Path) -> dict[str, dict[str, Any]]:
    rows = {}
    for n,line in enumerate(path.read_text(encoding="utf-8").splitlines(),1):
        if not line.strip(): continue
        try: row=json.loads(line)
        except json.JSONDecodeError as exc: raise ValueError(f"invalid JSON on line {n}: {exc}") from exc
        if not isinstance(row,dict) or not isinstance(row.get("id"),str) or not row["id"]:
            raise ValueError(f"line {n} must be an object with a non-empty id")
        if row["id"] in rows: raise ValueError(f"duplicate prediction ID: {row['id']}")
        rows[row["id"]]=row
    if not rows: raise ValueError("prediction file is empty")
    return rows

def main() -> None:
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset",type=Path); parser.add_argument("predictions",type=Path)
    args=parser.parse_args()
    dataset=json.loads(args.dataset.read_text(encoding="utf-8"))
    from evaluation.synthetic_fact_benchmark import validate_fact_dataset
    errors = validate_fact_dataset(dataset)
    if errors:
        raise SystemExit("Invalid fact dataset: " + "; ".join(errors))
    report = evaluate_fact_run(dataset,load_jsonl(args.predictions))
    report["bootstrap_confidence_intervals"] = bootstrap_fact_confidence_intervals(report)
    print(json.dumps(report,indent=2,sort_keys=True))

if __name__=="__main__": main()
