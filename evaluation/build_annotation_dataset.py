#!/usr/bin/env python3
"""Build a pre-annotation dataset from reviewed, source-captured candidates."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any
import sys

REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
if str(REPOSITORY_ROOT) not in sys.path:
    sys.path.insert(0, str(REPOSITORY_ROOT))

from evaluation.validate_dataset import validate_dataset


def build_annotation_dataset(
    candidate_dir: Path,
    *,
    dataset_id: str = "verityx_candidate_pilot",
    version: str = "0.1.0",
) -> dict[str, Any]:
    cases = []
    for path in sorted(candidate_dir.glob("*.json")):
        candidate = json.loads(path.read_text(encoding="utf-8"))
        candidate_id = candidate.get("id")
        if not isinstance(candidate_id, str) or not candidate_id.strip():
            raise ValueError(f"{path.name}: candidate id is missing")
        sources = candidate.get("evidence_snapshot")
        if not isinstance(sources, list) or not sources:
            raise ValueError(f"{path.name}: evidence_snapshot must be non-empty")
        for source in sources:
            if not isinstance(source, dict):
                raise ValueError(f"{path.name}: source entry must be an object")
            for field in ("captured_at", "snapshot_sha256", "snapshot_path"):
                if not source.get(field):
                    raise ValueError(f"{path.name}/{source.get('source_id')}: missing captured {field}")
        if candidate.get("gold_status") is not None or candidate.get("annotation") is not None:
            raise ValueError(f"{path.name}: candidate must remain unlabeled before independent annotation")
        provenance = candidate.get("provenance")
        if not isinstance(provenance, dict) or not provenance.get("origin"):
            raise ValueError(f"{path.name}: provenance.origin is required")
        cases.append({
            "id": candidate_id,
            "claim": candidate["claim"],
            "split": candidate.get("split", "development"),
            "evidence_snapshot": sources,
            "retrieval": candidate.get("retrieval", {}),
            "provenance": provenance,
            "claim_family": candidate.get("claim_family"),
            "difficulty_tags": candidate.get("difficulty_tags", []),
        })

    if not cases:
        raise ValueError(f"No candidate JSON files found in {candidate_dir}")
    dataset = {
        "dataset_id": dataset_id,
        "version": version,
        "status": "development",
        "annotation_stage": "pre_annotation",
        "cases": cases,
    }
    errors = validate_dataset(dataset, require_annotations=False)
    if errors:
        raise ValueError("Generated annotation dataset is invalid: " + "; ".join(errors))
    return dataset


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--candidate-dir", type=Path, default=Path("evaluation/drafts/candidates"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--dataset-id", default="verityx_candidate_pilot")
    parser.add_argument("--version", default="0.1.0")
    args = parser.parse_args()
    try:
        dataset = build_annotation_dataset(
            args.candidate_dir, dataset_id=args.dataset_id, version=args.version
        )
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open("x", encoding="utf-8", newline="\n") as handle:
            json.dump(dataset, handle, ensure_ascii=False, indent=2)
            handle.write("\n")
    except (OSError, json.JSONDecodeError, KeyError, ValueError) as exc:
        raise SystemExit(str(exc))
    print(f"Built pre-annotation dataset with {len(dataset['cases'])} cases: {args.output}")
    print("No gold labels or author annotations were created.")


if __name__ == "__main__":
    main()
