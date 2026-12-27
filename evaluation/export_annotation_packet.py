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
            # relation is deliberately omitted: it can reveal the dataset author's
            # interpretation of a source and compromise independent annotation.
            sources.append({
                key: source.get(key)
                for key in ("source_id", "title", "url", "domain", "captured_at", "passages")
                if key in source
            })
        cases.append({
            "id": case["id"],
            "split": case["split"],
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
            "Annotate only the supplied claim and frozen evidence snapshot.",
            "Do not browse for additional evidence.",
            "Do not consult other annotators or model predictions.",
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
        with args.output.open("x", encoding="utf-8", newline="\n") as handle:
            json.dump(packet, handle, ensure_ascii=False, indent=2)
            handle.write("\n")
    except (OSError, json.JSONDecodeError, ValueError) as exc:
        raise SystemExit(str(exc))
    print(f"Exported {len(packet['cases'])} blinded cases for {packet['annotator_id']} to {args.output}")
    print(f"Dataset SHA-256: {packet['dataset']['sha256']}")


if __name__ == "__main__":
    main()
