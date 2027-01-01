#!/usr/bin/env python3
"""Export a blinded annotation packet without exposing dataset gold labels."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
if str(REPOSITORY_ROOT) not in sys.path:
    sys.path.insert(0, str(REPOSITORY_ROOT))

from evaluation.dataset_manifest import dataset_sha256
from evaluation.validate_dataset import validate_dataset


def build_annotation_packet(dataset: dict[str, Any], annotator_id: str) -> dict[str, Any]:
    if not isinstance(annotator_id, str) or not annotator_id.strip():
        raise ValueError("annotator_id must be a non-empty string")
    errors = validate_dataset(dataset, require_annotations=False)
    if errors:
        raise ValueError("Invalid source dataset: " + "; ".join(errors))

    cases = []
    for case in dataset["cases"]:
        sources = []
        for source in case["evidence_snapshot"]:
            # Exclude author-assigned source relations and other interpretive metadata.
            sources.append({
                key: source.get(key)
                for key in ("source_id", "title", "url", "domain", "captured_at", "passages")
                if key in source
            })
        cases.append({
            "id": case["id"],
            "claim": case["claim"],
            "evidence_snapshot": sources,
        })

    return {
        "schema_version": "verityx_blinded_annotation_packet_v1",
        "dataset": {
            "dataset_id": dataset["dataset_id"],
            "version": dataset["version"],
            "sha256": dataset_sha256(dataset),
            "case_count": len(cases),
        },
        "annotator_id": annotator_id.strip(),
        "instructions": [
            "Annotate only the supplied claim and frozen evidence snapshot; do not browse for additional evidence.",
            "Do not consult other annotators, model predictions, model rationales, or dataset-author labels.",
            "Judge the exact proposition in the claim. Record the source_id and a short exact quote for each material supporting or contradicting fact in your rationale.",
            "For numerical claims, check the quantity, unit, population or denominator, time period, and precision. Do not treat a rounded or regional value, a confidence interval, or a derived estimate as proof of an exact country-level or point estimate unless the supplied evidence supports that inference.",
            "Assess whether sources are genuinely independent. Sources repeating the same upstream report or dataset are not independent corroboration; note shared provenance when visible from the supplied evidence.",
            "Distinguish insufficient evidence from potentially stale evidence. Missing, inaccessible, ambiguous, or non-specific support is not by itself evidence that a claim is stale.",
            "For temporal or versioned claims, distinguish the event being dated (for example announcement, publication, release candidate, stable release, maintenance release, security fix, ratification, assent, or commencement). Do not substitute one milestone for another.",
            "Use contradicted only when supplied evidence directly conflicts with the claim. If material evidence is absent, ambiguous, or unresolved, use insufficient_evidence.",
            "Return one JSONL record per case with id, label, rationale, and dataset_sha256 copied exactly from this packet.",
            "Allowed labels: current, potentially_stale, contradicted, insufficient_evidence.",
        ],
        "cases": cases,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path)
    parser.add_argument("--annotator-id", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    try:
        dataset = json.loads(args.dataset.read_text(encoding="utf-8"))
        packet = build_annotation_packet(dataset, args.annotator_id)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open("x", encoding="utf-8", newline="\\n") as handle:
            json.dump(packet, handle, ensure_ascii=False, indent=2)
            handle.write("\\n")
    except (OSError, json.JSONDecodeError, ValueError) as exc:
        raise SystemExit(str(exc))
    print(f"Exported {len(packet['cases'])} blinded cases for {packet['annotator_id']} to {args.output}")
    print(f"Dataset SHA-256: {packet['dataset']['sha256']}")


if __name__ == "__main__":
    main()
