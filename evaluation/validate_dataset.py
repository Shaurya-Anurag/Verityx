#!/usr/bin/env python3
"""Validate a frozen VerityX benchmark dataset before evaluation."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

LABELS = {"current", "potentially_stale", "contradicted", "insufficient_evidence"}
SPLITS = {"development", "validation", "test"}


def validate_dataset(
    payload: Any, require_reviewed: bool = False, require_annotations: bool = True
) -> list[str]:
    errors: list[str] = []
    if not isinstance(payload, dict):
        return ["dataset root must be a JSON object"]

    for field in ("dataset_id", "version", "status", "cases"):
        if field not in payload:
            errors.append(f"missing dataset field: {field}")
    for field in ("dataset_id", "version", "status"):
        if field in payload and (not isinstance(payload[field], str) or not payload[field].strip()):
            errors.append(f"dataset.{field} must be a non-empty string")
    status = payload.get("status")
    if not isinstance(status, str) or status not in {
        "development", "pilot_not_benchmark", "frozen"
    }:
        errors.append(
            "dataset.status must be development, pilot_not_benchmark, or frozen"
        )
    if require_reviewed:
        review = payload.get("annotation_review")
        if not isinstance(review, dict) or review.get("method") != "two_independent_annotators_with_adjudication":
            errors.append("frozen dataset requires annotation_review metadata from the independent annotation finalizer")
        else:
            reviewers = review.get("annotators")
            if not isinstance(reviewers, list) or len(reviewers) != 2 or any(not isinstance(x, str) or not x.strip() for x in reviewers) or len(set(reviewers)) != 2:
                errors.append("annotation_review.annotators must contain two distinct non-empty reviewer IDs")
            source_hash = review.get("source_dataset_sha256")
            if not isinstance(source_hash, str) or len(source_hash) != 64 or any(ch not in "0123456789abcdef" for ch in source_hash):
                errors.append("annotation_review.source_dataset_sha256 must be a lowercase SHA-256 digest")

    cases = payload.get("cases")
    if not isinstance(cases, list) or not cases:
        return errors + ["cases must be a non-empty array"]

    seen: set[str] = set()
    for index, case in enumerate(cases):
        prefix = f"cases[{index}]"
        if not isinstance(case, dict):
            errors.append(f"{prefix} must be an object")
            continue
        case_id = case.get("id")
        if not isinstance(case_id, str) or not case_id.strip():
            errors.append(f"{prefix}.id must be a non-empty string")
        elif case_id in seen:
            errors.append(f"duplicate case id: {case_id}")
        else:
            seen.add(case_id)

        if not isinstance(case.get("claim"), str) or len(case["claim"].strip()) < 8:
            errors.append(f"{prefix}.claim must contain at least 8 characters")
        split = case.get("split")
        if not isinstance(split, str) or split not in SPLITS:
            errors.append(f"{prefix}.split must be one of {sorted(SPLITS)}")
        gold_status = case.get("gold_status")
        if require_annotations and (
            not isinstance(gold_status, str) or gold_status not in LABELS
        ):
            errors.append(f"{prefix}.gold_status is missing or invalid")

        annotation = case.get("annotation")
        if require_annotations and (not isinstance(annotation, dict) or not str(annotation.get("rationale", "")).strip()):
            errors.append(f"{prefix}.annotation.rationale is required")
        elif require_annotations and isinstance(annotation, dict):
            annotator_count = annotation.get("annotator_count")
            if not isinstance(annotator_count, int) or isinstance(annotator_count, bool) or annotator_count < 1:
                errors.append(f"{prefix}.annotation.annotator_count must be a positive integer")
            elif require_reviewed and annotator_count < 2:
                errors.append(f"{prefix} has not received independent two-annotator review")

            if require_reviewed and isinstance(annotation, dict):
                independent = annotation.get("independent_annotations")
                review = payload.get("annotation_review")
                reviewers = review.get("annotators", []) if isinstance(review, dict) and isinstance(review.get("annotators"), list) and all(isinstance(x, str) for x in review.get("annotators")) else []
                if not isinstance(independent, dict) or len(independent) != 2 or set(independent) != set(reviewers):
                    errors.append(f"{prefix}.annotation.independent_annotations must preserve both declared reviewers")
                else:
                    labels = []
                    for reviewer, record in independent.items():
                        if not isinstance(record, dict) or not isinstance(record.get("label"), str) or record.get("label") not in LABELS or not isinstance(record.get("rationale"), str) or not record["rationale"].strip():
                            errors.append(f"{prefix}.annotation.independent_annotations[{reviewer!r}] must contain a valid label and rationale")
                        else:
                            labels.append(record["label"])
                    decision = annotation.get("adjudication")
                    if not isinstance(decision, dict):
                        errors.append(f"{prefix}.annotation.adjudication is required")
                    elif len(labels) == 2 and labels[0] == labels[1]:
                        if decision.get("status") != "agreement" or decision.get("label") != case.get("gold_status"):
                            errors.append(f"{prefix} agreement record must match the consensus gold label")
                    elif len(labels) == 2:
                        if decision.get("status") != "adjudicated" or decision.get("label") != case.get("gold_status"):
                            errors.append(f"{prefix} disagreement must have an adjudicated label matching gold_status")
                        if not isinstance(decision.get("adjudicator_id"), str) or not decision["adjudicator_id"].strip() or not isinstance(decision.get("rationale"), str) or not decision["rationale"].strip():
                            errors.append(f"{prefix} disagreement requires adjudicator_id and rationale")

        sources = case.get("evidence_snapshot")
        if not isinstance(sources, list) or not sources:
            errors.append(f"{prefix}.evidence_snapshot must contain at least one source")
            continue
        source_ids: set[str] = set()
        for source_index, source in enumerate(sources):
            sp = f"{prefix}.evidence_snapshot[{source_index}]"
            if not isinstance(source, dict):
                errors.append(f"{sp} must be an object")
                continue
            sid = source.get("source_id")
            if not isinstance(sid, str) or not sid.strip() or sid in source_ids:
                errors.append(f"{sp}.source_id must be non-empty and unique within the case")
            else:
                source_ids.add(sid)
            url = source.get("url", "")
            if not isinstance(url, str) or not url.startswith(("https://", "http://")):
                errors.append(f"{sp}.url must be an HTTP(S) URL")
            if not isinstance(source.get("title"), str) or not source["title"].strip():
                errors.append(f"{sp}.title is required")
            passages = source.get("passages")
            if not isinstance(passages, list) or not passages or any(
                not isinstance(p, str) or not p.strip() for p in passages
            ):
                errors.append(f"{sp}.passages must contain non-empty strings")

        if require_annotations and isinstance(annotation, dict) and "gold_facts" in annotation:
            gold_facts = annotation["gold_facts"]
            if not isinstance(gold_facts, list):
                errors.append(f"{prefix}.annotation.gold_facts must be an array")
            else:
                source_text = {}
                for source in sources:
                    if isinstance(source, dict) and isinstance(source.get("source_id"), str):
                        passages = source.get("passages")
                        if isinstance(passages, list) and all(isinstance(p, str) for p in passages):
                            source_text[source["source_id"]] = "\n".join(passages)
                required_fact_fields = ("source_id", "subject", "event_type", "predicate", "value", "quote")
                seen_facts = set()
                for fact_index, fact in enumerate(gold_facts):
                    fp = f"{prefix}.annotation.gold_facts[{fact_index}]"
                    if not isinstance(fact, dict):
                        errors.append(f"{fp} must be an object")
                        continue
                    for field in required_fact_fields:
                        if not isinstance(fact.get(field), str) or not fact[field].strip():
                            errors.append(f"{fp}.{field} must be a non-empty string")
                    sid, quote = fact.get("source_id"), fact.get("quote")
                    if isinstance(sid, str) and sid not in source_text:
                        errors.append(f"{fp}.source_id references an unknown evidence source")
                    elif isinstance(sid, str) and isinstance(quote, str) and quote and quote not in source_text[sid]:
                        errors.append(f"{fp}.quote is not a verbatim substring of its evidence source")
                    identity = tuple(fact.get(field) for field in required_fact_fields[:5])
                    if all(isinstance(value, str) and value.strip() for value in identity):
                        if identity in seen_facts:
                            errors.append(f"{fp} duplicates an earlier gold fact")
                        seen_facts.add(identity)

        provenance = case.get("provenance")
        if not isinstance(provenance, dict) or not str(provenance.get("origin", "")).strip():
            errors.append(f"{prefix}.provenance.origin is required")

    if require_reviewed and not require_annotations:
        errors.append("require_reviewed cannot be used without annotation validation")
    if require_reviewed and payload.get("status") != "frozen":
        errors.append("reviewed benchmark must declare status='frozen'")
    return errors


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path)
    parser.add_argument("--require-reviewed", action="store_true")
    parser.add_argument(
        "--pre-annotation",
        action="store_true",
        help="validate an unlabeled dataset before independent human annotation",
    )
    args = parser.parse_args()
    try:
        payload = json.loads(args.dataset.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise SystemExit(f"Could not read valid JSON dataset: {exc}")
    errors = validate_dataset(
        payload,
        require_reviewed=args.require_reviewed,
        require_annotations=not args.pre_annotation,
    )
    if errors:
        print("DATASET INVALID")
        for error in errors:
            print(f"- {error}")
        raise SystemExit(1)
    print(f"DATASET VALID: {len(payload['cases'])} cases; status={payload['status']}")


if __name__ == "__main__":
    main()
