#!/usr/bin/env python3
"""Evaluate focal-subject canonicalization against a small adversarial audit set.

This is an audit harness, not a benchmark and not a factuality evaluator.
Expected outcomes describe the intended normalization policy only.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
if str(REPOSITORY_ROOT) not in sys.path:
    sys.path.insert(0, str(REPOSITORY_ROOT))

from evaluation.fact_extraction import canonicalize_focal_entity_subjects  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--cases",
        type=Path,
        default=REPOSITORY_ROOT / "evaluation" / "adversarial_subject_cases.json",
    )
    parser.add_argument("--output", type=Path, help="Optional path for a JSON report.")
    args = parser.parse_args()

    cases = json.loads(args.cases.read_text(encoding="utf-8"))
    results = []
    for case in cases:
        fact = {"subject": case["subject"], "quote": case["quote"]}
        try:
            normalized = canonicalize_focal_entity_subjects([fact], case["focal"])[0]
            observed = "accept"
            normalized_subject = normalized["subject"]
            error = None
        except (TypeError, ValueError) as exc:
            observed = "reject"
            normalized_subject = None
            error = f"{type(exc).__name__}: {exc}"

        results.append(
            {
                "id": case["id"],
                "expected": case["expected"],
                "observed": observed,
                "match": observed == case["expected"],
                "reason": case["reason"],
                "normalized_subject": normalized_subject,
                "error": error,
            }
        )

    report = {
        "audit_id": "verityx-focal-subject-canonicalization-adversarial-v1",
        "case_count": len(results),
        "matches": sum(row["match"] for row in results),
        "mismatches": sum(not row["match"] for row in results),
        "results": results,
        "limitations": [
            "Small hand-authored diagnostic set; not a benchmark.",
            "Expected outcomes are policy expectations, not independently annotated factuality labels.",
            "Acceptance tests normalization only; it does not establish whether the quoted proposition is true.",
        ],
    }
    rendered = json.dumps(report, indent=2, ensure_ascii=False) + "\n"
    print(rendered, end="")
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(rendered, encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
