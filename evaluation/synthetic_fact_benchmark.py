#!/usr/bin/env python3
"""Generate a deterministic, no-human-reference benchmark for source fact extraction."""
from __future__ import annotations

import argparse
import json
import random
from datetime import date, timedelta
from pathlib import Path
from typing import Any
import sys

REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
if str(REPOSITORY_ROOT) not in sys.path:
    sys.path.insert(0, str(REPOSITORY_ROOT))

from evaluation.validate_dataset import validate_dataset

GENERATOR_VERSION = "synthetic_fact_benchmark_v1"
FACT_FIELDS = ("source_id", "subject", "event_type", "predicate", "value", "quote")
EVENTS = (
    {"event_type": "stable release", "predicate": "release date", "claim_name": "stable release",
     "template": "The stable release of {subject} was published on {date}."},
    {"event_type": "alpha release", "predicate": "release date", "claim_name": "alpha release",
     "template": "The alpha release of {subject} was published on {date}."},
    {"event_type": "beta release", "predicate": "release date", "claim_name": "beta release",
     "template": "The beta release of {subject} was published on {date}."},
    {"event_type": "maintenance release", "predicate": "release date", "claim_name": "maintenance release",
     "template": "The maintenance release of {subject} was published on {date}."},
    {"event_type": "security update", "predicate": "issue date", "claim_name": "security update",
     "template": "The security update for {subject} was issued on {date}."},
)


def _render_fact(source_id: str, subject: str, event: dict[str, str], event_date: date) -> dict[str, str]:
    value = event_date.isoformat()
    quote = event["template"].format(subject=subject, date=value)
    return {"source_id": source_id, "subject": subject, "event_type": event["event_type"],
            "predicate": event["predicate"], "value": value, "quote": quote}


def _split_for(index: int) -> str:
    bucket = index % 10
    return "development" if bucket < 7 else "validation" if bucket < 9 else "test"


def _build_case(index: int, rng: random.Random) -> dict[str, Any]:
    subject = f"Project Atlas-{index:04d}"
    decoy_subject = f"Project Borealis-{index:04d}"
    target_event = EVENTS[(index - 1) % len(EVENTS)]
    related_event = rng.choice([item for item in EVENTS if item != target_event])
    target_date = date(2025, 1, 1) + timedelta(days=rng.randrange(0, 900))
    related_date = target_date - timedelta(days=rng.randrange(20, 500))
    decoy_date = target_date + timedelta(days=rng.randrange(10, 700))
    target_fact = _render_fact("S1", subject, target_event, target_date)
    related_fact = _render_fact("S2", subject, related_event, related_date)
    decoy_fact_1 = _render_fact("S1", decoy_subject, rng.choice(EVENTS), decoy_date)
    decoy_fact_2 = _render_fact("S2", decoy_subject, rng.choice(EVENTS), target_date - timedelta(days=7))
    claim = f"What was the {target_event['claim_name']} date for {subject}?"
    case_id = f"synthetic-fact-{index:04d}"
    return {
        "id": case_id, "split": _split_for(index), "claim": claim,
        "annotation": {"reference_type": "programmatic_oracle", "gold_facts": [target_fact, related_fact]},
        "evidence_snapshot": [
            {"source_id": "S1", "title": f"{subject} release record",
             "url": f"https://source-a.example/{case_id}/release-record", "domain": "source-a.example",
             "passages": [target_fact["quote"], decoy_fact_1["quote"]]},
            {"source_id": "S2", "title": f"{subject} milestone history",
             "url": f"https://source-b.example/{case_id}/milestone-history", "domain": "source-b.example",
             "passages": [related_fact["quote"], decoy_fact_2["quote"]]},
        ],
        "retrieval": {"provider": "synthetic_generator", "query": claim, "retrieved_at": None,
                      "snapshot_completeness": "fully_generated_controlled_evidence"},
        "provenance": {"origin": "deterministic_synthetic_generator", "generator": GENERATOR_VERSION,
                       "seeded_case_index": index, "reference_standard": "programmatic_oracle"},
    }


def validate_fact_dataset(dataset: dict[str, Any]) -> list[str]:
    """Validate structure and exact source grounding without requiring human labels."""
    errors = validate_dataset(dataset, require_annotations=False)
    if errors:
        return errors
    for case_index, case in enumerate(dataset["cases"]):
        prefix = f"cases[{case_index}]"
        annotation = case.get("annotation")
        if not isinstance(annotation, dict):
            errors.append(f"{prefix}.annotation must contain gold_facts")
            continue
        facts = annotation.get("gold_facts")
        if not isinstance(facts, list):
            errors.append(f"{prefix}.annotation.gold_facts must be an array")
            continue
        source_text = {s["source_id"]: "\n".join(s["passages"]) for s in case["evidence_snapshot"]}
        seen = set()
        for fact_index, fact in enumerate(facts):
            fp = f"{prefix}.annotation.gold_facts[{fact_index}]"
            if not isinstance(fact, dict):
                errors.append(f"{fp} must be an object")
                continue
            missing = [field for field in FACT_FIELDS if not isinstance(fact.get(field), str) or not fact[field].strip()]
            if missing:
                errors.append(f"{fp} missing non-empty fields: {missing}")
                continue
            sid = fact["source_id"]
            if sid not in source_text:
                errors.append(f"{fp} references unknown source_id {sid!r}")
            elif fact["quote"] not in source_text[sid]:
                errors.append(f"{fp}.quote is not a verbatim source substring")
            identity = tuple(fact[field] for field in FACT_FIELDS[:5])
            if identity in seen:
                errors.append(f"{fp} duplicates an earlier reference fact")
            seen.add(identity)
    return errors


def build_synthetic_fact_dataset(*, count: int = 100, seed: int = 20261228) -> dict[str, Any]:
    if isinstance(count, bool) or not isinstance(count, int) or count < 10:
        raise ValueError("count must be an integer >= 10")
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise ValueError("seed must be an integer")
    rng = random.Random(seed)
    cases = [_build_case(index, rng) for index in range(1, count + 1)]
    dataset = {
        "dataset_id": "verityx-synthetic-fact-extraction", "version": "1.0.0",
        "status": "pilot_not_benchmark", "reference_standard": "programmatic_oracle",
        "generator": {"name": GENERATOR_VERSION, "seed": seed, "case_count": count,
                      "split_policy": "70% development, 20% validation, 10% test by stable case index"},
        "scope": {
            "task": "source-attributed atomic fact extraction",
            "event_families": [item["event_type"] for item in EVENTS],
            "controlled_distractors": ["same-subject related event milestone",
                                       "different-subject facts with plausible dates"],
            "ground_truth": "Facts are generated from the same deterministic templates as the source passages.",
            "limitations": [
                "Synthetic template performance does not establish real-world factual accuracy.",
                "The generator and oracle share construction rules; results measure controlled extraction behaviour.",
                "The dataset does not evaluate live retrieval, publisher authority, or source independence.",
            ],
        },
        "cases": cases,
    }
    errors = validate_fact_dataset(dataset)
    if errors:
        raise ValueError("Generated fact dataset is invalid: " + "; ".join(errors))
    return dataset


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--count", type=int, default=100)
    parser.add_argument("--seed", type=int, default=20261228)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    try:
        dataset = build_synthetic_fact_dataset(count=args.count, seed=args.seed)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open("x", encoding="utf-8", newline="\n") as handle:
            json.dump(dataset, handle, ensure_ascii=False, indent=2)
            handle.write("\n")
    except (OSError, ValueError) as exc:
        raise SystemExit(str(exc)) from exc
    splits = {split: sum(case["split"] == split for case in dataset["cases"])
              for split in ("development", "validation", "test")}
    print(f"Generated {len(dataset['cases'])} cases; reference=programmatic_oracle; splits={splits}")
    print("Controlled synthetic extraction evaluation only; not a real-world factuality benchmark.")


if __name__ == "__main__":
    main()
