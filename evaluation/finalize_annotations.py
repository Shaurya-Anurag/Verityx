#!/usr/bin/env python3
"""Create a reviewed dataset from two independent annotations and adjudications."""
from __future__ import annotations

import argparse
import copy
import json
import sys
from pathlib import Path
from typing import Any

REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
if str(REPOSITORY_ROOT) not in sys.path:
    sys.path.insert(0, str(REPOSITORY_ROOT))

from evaluation.dataset_manifest import dataset_sha256
from evaluation.evaluate_annotations import agreement_report, load_annotations
from evaluation.validate_dataset import validate_dataset


def finalize_dataset(
    dataset: dict[str, Any],
    first: dict[str, dict[str, str]],
    second: dict[str, dict[str, str]],
    *,
    annotator_a: str,
    annotator_b: str,
    adjudication_queue: dict[str, Any] | None = None,
    freeze: bool = False,
) -> dict[str, Any]:
    if not annotator_a.strip() or not annotator_b.strip() or annotator_a.strip() == annotator_b.strip():
        raise ValueError("two distinct, non-empty annotator IDs are required")
    errors = validate_dataset(dataset, require_annotations=False)
    if errors:
        raise ValueError("Invalid source dataset: " + "; ".join(errors))

    report = agreement_report(first, second, annotator_a=annotator_a, annotator_b=annotator_b)
    original_hash = dataset_sha256(dataset)
    if report["dataset_sha256"] != original_hash:
        raise ValueError("annotation packet hash does not match source dataset")
    cases_by_id = {case["id"]: case for case in dataset["cases"]}
    if set(first) != set(cases_by_id):
        raise ValueError("annotation IDs do not exactly match source dataset case IDs")

    disagreements = {item["id"] for item in report["disagreements"]}
    decisions: dict[str, dict[str, Any]] = {}
    if disagreements:
        if not isinstance(adjudication_queue, dict):
            raise ValueError("adjudication queue is required when annotators disagree")
        if adjudication_queue.get("dataset_sha256") != original_hash:
            raise ValueError("adjudication queue dataset hash does not match source dataset")
        queue_cases = adjudication_queue.get("cases")
        if not isinstance(queue_cases, list):
            raise ValueError("adjudication queue cases must be an array")
        queue_ids = [item.get("id") for item in queue_cases if isinstance(item, dict)]
        if len(queue_ids) != len(queue_cases) or set(queue_ids) != disagreements or len(queue_ids) != len(disagreements):
            raise ValueError("adjudication queue must contain each disagreement exactly once and no other cases")
        for item in queue_cases:
            case_id = item["id"]
            label = item.get("adjudicated_label")
            rationale = item.get("adjudication_rationale")
            adjudicator = item.get("adjudicator_id")
            if not isinstance(label, str) or label not in {"current", "potentially_stale", "contradicted", "insufficient_evidence"}:
                raise ValueError(f"missing or invalid adjudicated_label for {case_id}")
            if not isinstance(rationale, str) or not rationale.strip():
                raise ValueError(f"adjudication_rationale required for {case_id}")
            if not isinstance(adjudicator, str) or not adjudicator.strip():
                raise ValueError(f"adjudicator_id required for {case_id}")
            decisions[case_id] = {
                "label": label,
                "rationale": rationale.strip(),
                "adjudicator_id": adjudicator.strip(),
            }
    elif adjudication_queue is not None and adjudication_queue.get("cases") not in ([], None):
        raise ValueError("adjudication queue contains cases despite no annotation disagreements")

    result = copy.deepcopy(dataset)
    result["status"] = "frozen" if freeze else "pilot_not_benchmark"
    result["annotation_stage"] = "reviewed"
    result["annotation_review"] = {
        "method": "two_independent_annotators_with_adjudication",
        "annotators": [annotator_a.strip(), annotator_b.strip()],
        "pre_adjudication_observed_agreement": report["observed_agreement"],
        "pre_adjudication_cohen_kappa": report["cohen_kappa"],
        "disagreement_count": report["disagreement_count"],
        "source_dataset_sha256": original_hash,
    }

    for case in result["cases"]:
        case_id = case["id"]
        a, b = first[case_id], second[case_id]
        if case_id in disagreements:
            decision = decisions[case_id]
            final_label = decision["label"]
            rationale = decision["rationale"]
            adjudication = {
                "status": "adjudicated",
                "adjudicator_id": decision["adjudicator_id"],
                "rationale": decision["rationale"],
                "label": decision["label"],
            }
        else:
            final_label = a["label"]
            rationale = (
                f"Independent agreement between {annotator_a} and {annotator_b}. "
                f"{annotator_a}: {a['rationale']} {annotator_b}: {b['rationale']}"
            )
            adjudication = {"status": "agreement", "adjudicator_id": None, "rationale": None, "label": final_label}

        case["gold_status"] = final_label
        annotation = case.get("annotation")
        if not isinstance(annotation, dict):
            annotation = {}
        annotation["rationale"] = rationale
        annotation["annotator_count"] = 2
        annotation["independent_annotations"] = {
            annotator_a: {"label": a["label"], "rationale": a["rationale"]},
            annotator_b: {"label": b["label"], "rationale": b["rationale"]},
        }
        annotation["adjudication"] = adjudication
        case["annotation"] = annotation

    if freeze:
        final_errors = validate_dataset(result, require_reviewed=True)
        if final_errors:
            raise ValueError("Cannot freeze reviewed dataset: " + "; ".join(final_errors))
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path)
    parser.add_argument("annotations_a", type=Path)
    parser.add_argument("annotations_b", type=Path)
    parser.add_argument("--annotator-a", required=True)
    parser.add_argument("--annotator-b", required=True)
    parser.add_argument("--adjudication-queue", type=Path)
    parser.add_argument("--freeze", action="store_true", help="Mark frozen only after all disagreements are adjudicated.")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    try:
        dataset = json.loads(args.dataset.read_text(encoding="utf-8"))
        first, second = load_annotations(args.annotations_a), load_annotations(args.annotations_b)
        queue = json.loads(args.adjudication_queue.read_text(encoding="utf-8")) if args.adjudication_queue else None
        result = finalize_dataset(
            dataset, first, second, annotator_a=args.annotator_a, annotator_b=args.annotator_b,
            adjudication_queue=queue, freeze=args.freeze,
        )
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open("x", encoding="utf-8", newline="\n") as handle:
            json.dump(result, handle, ensure_ascii=False, indent=2)
            handle.write("\n")
    except (OSError, json.JSONDecodeError, ValueError, KeyError) as exc:
        raise SystemExit(str(exc))
    print(f"Wrote {len(result['cases'])} reviewed cases to {args.output}; status={result['status']}")
    print(f"Final dataset SHA-256: {dataset_sha256(result)}")


if __name__ == "__main__":
    main()
