#!/usr/bin/env python3
"""Measure agreement between two independent annotation JSONL files."""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path
from typing import Any

REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
if str(REPOSITORY_ROOT) not in sys.path:
    sys.path.insert(0, str(REPOSITORY_ROOT))

from evaluation.dataset_manifest import dataset_sha256
from evaluation.validate_dataset import LABELS, validate_dataset

ORDERED_LABELS = ("current", "potentially_stale", "contradicted", "insufficient_evidence")


def load_annotations(path: Path) -> dict[str, dict[str, str]]:
    rows: dict[str, dict[str, str]] = {}
    for line_number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError as exc:
            raise ValueError(f"{path}: invalid JSON on line {line_number}: {exc}") from exc
        if not isinstance(row, dict):
            raise ValueError(f"{path}: line {line_number} must be an object")
        case_id, label, rationale = row.get("id"), row.get("label"), row.get("rationale")
        if not isinstance(case_id, str) or not case_id.strip():
            raise ValueError(f"{path}: line {line_number} has no non-empty id")
        if case_id in rows:
            raise ValueError(f"{path}: duplicate annotation for case {case_id!r}")
        if not isinstance(label, str) or label not in LABELS:
            raise ValueError(f"{path}: invalid label for case {case_id!r}: {label!r}")
        if not isinstance(rationale, str) or not rationale.strip():
            raise ValueError(f"{path}: rationale required for case {case_id!r}")
        dataset_hash = row.get("dataset_sha256")
        if not isinstance(dataset_hash, str) or len(dataset_hash) != 64 or any(ch not in "0123456789abcdef" for ch in dataset_hash):
            raise ValueError(f"{path}: valid dataset_sha256 required for case {case_id!r}")
        rows[case_id] = {"label": label, "rationale": rationale.strip(), "dataset_sha256": dataset_hash}
    if not rows:
        raise ValueError(f"{path}: no annotations found")
    return rows


def agreement_report(
    first: dict[str, dict[str, str]],
    second: dict[str, dict[str, str]],
    *,
    annotator_a: str = "annotator_a",
    annotator_b: str = "annotator_b",
) -> dict[str, Any]:
    if not annotator_a.strip() or not annotator_b.strip() or annotator_a.strip() == annotator_b.strip():
        raise ValueError("two distinct, non-empty annotator IDs are required")
    if set(first) != set(second):
        missing_b = sorted(set(first) - set(second))
        missing_a = sorted(set(second) - set(first))
        raise ValueError(f"annotation ID mismatch; missing_from_b={missing_b}, missing_from_a={missing_a}")

    hashes_a = {row["dataset_sha256"] for row in first.values()}
    hashes_b = {row["dataset_sha256"] for row in second.values()}
    if len(hashes_a) != 1 or len(hashes_b) != 1 or hashes_a != hashes_b:
        raise ValueError("annotation files must each use one identical dataset SHA-256")
    dataset_hash = next(iter(hashes_a))
    ids = sorted(first)
    matrix = {a: {b: 0 for b in ORDERED_LABELS} for a in ORDERED_LABELS}
    counts_a, counts_b = Counter(), Counter()
    disagreements = []
    for case_id in ids:
        a, b = first[case_id]["label"], second[case_id]["label"]
        matrix[a][b] += 1
        counts_a[a] += 1
        counts_b[b] += 1
        if a != b:
            disagreements.append({
                "id": case_id,
                "annotator_a_label": a,
                "annotator_b_label": b,
                "annotator_a_rationale": first[case_id]["rationale"],
                "annotator_b_rationale": second[case_id]["rationale"],
            })

    n = len(ids)
    observed = sum(matrix[label][label] for label in ORDERED_LABELS) / n
    expected = sum(counts_a[label] * counts_b[label] for label in ORDERED_LABELS) / (n * n)
    kappa = (observed - expected) / (1.0 - expected) if expected < 1.0 else None
    return {
        "n_cases": n,
        "dataset_sha256": dataset_hash,
        "annotators": {"a": annotator_a, "b": annotator_b},
        "observed_agreement": observed,
        "expected_agreement_by_chance": expected,
        "cohen_kappa": kappa,
        "kappa_status": "defined" if kappa is not None else "undefined_perfect_marginal_agreement",
        "disagreement_count": len(disagreements),
        "disagreement_rate": len(disagreements) / n,
        "label_counts": {
            "annotator_a": {label: counts_a[label] for label in ORDERED_LABELS},
            "annotator_b": {label: counts_b[label] for label in ORDERED_LABELS},
        },
        "confusion_matrix_rows_a_columns_b": matrix,
        "disagreements": disagreements,
        "interpretation_warning": (
            "Cohen's kappa is descriptive and sensitive to prevalence. Report the raw agreement, "
            "label distributions, sample size and disagreement cases alongside it. Agreement is "
            "not proof that labels are correct. Calculate before adjudication."
        ),
    }


def build_adjudication_queue(
    dataset: dict[str, Any],
    report: dict[str, Any],
    first: dict[str, dict[str, str]],
    second: dict[str, dict[str, str]],
) -> dict[str, Any]:
    errors = validate_dataset(dataset, require_annotations=False)
    if errors:
        raise ValueError("Invalid adjudication dataset: " + "; ".join(errors))
    if dataset_sha256(dataset) != report["dataset_sha256"]:
        raise ValueError("adjudication dataset hash does not match annotation packet hash")
    cases = {case["id"]: case for case in dataset["cases"]}
    if set(first) != set(cases) or set(second) != set(cases):
        raise ValueError("annotation IDs do not exactly match adjudication dataset case IDs")
    queue = []
    for disagreement in report["disagreements"]:
        case = cases[disagreement["id"]]
        queue.append({
            "id": case["id"],
            "claim": case["claim"],
            "evidence_snapshot": case["evidence_snapshot"],
            "independent_annotations": {
                "annotator_a": first[case["id"]],
                "annotator_b": second[case["id"]],
            },
            "adjudicated_label": None,
            "adjudication_rationale": None,
            "adjudicator_id": None,
        })
    return {
        "schema_version": "verityx_adjudication_queue_v1",
        "dataset_id": dataset.get("dataset_id"),
        "dataset_version": dataset.get("version"),
        "dataset_sha256": report["dataset_sha256"],
        "disagreement_count": len(queue),
        "cases": queue,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("annotations_a", type=Path)
    parser.add_argument("annotations_b", type=Path)
    parser.add_argument("--annotator-a", default="annotator_a")
    parser.add_argument("--annotator-b", default="annotator_b")
    parser.add_argument("--report", type=Path)
    parser.add_argument("--dataset", type=Path, help="Dataset used to construct a source-complete adjudication queue.")
    parser.add_argument("--disagreements-out", type=Path)
    args = parser.parse_args()

    try:
        first, second = load_annotations(args.annotations_a), load_annotations(args.annotations_b)
        report = agreement_report(first, second, annotator_a=args.annotator_a, annotator_b=args.annotator_b)
        if args.report:
            args.report.parent.mkdir(parents=True, exist_ok=True)
            with args.report.open("x", encoding="utf-8", newline="\n") as handle:
                json.dump(report, handle, ensure_ascii=False, indent=2)
                handle.write("\n")
        if args.disagreements_out:
            if not args.dataset:
                raise ValueError("--dataset is required with --disagreements-out")
            dataset = json.loads(args.dataset.read_text(encoding="utf-8"))
            dataset_ids = {case["id"] for case in dataset.get("cases", [])}
            if set(first) != dataset_ids:
                raise ValueError("annotation IDs do not exactly match dataset case IDs")
            queue = build_adjudication_queue(dataset, report, first, second)
            args.disagreements_out.parent.mkdir(parents=True, exist_ok=True)
            with args.disagreements_out.open("x", encoding="utf-8", newline="\n") as handle:
                json.dump(queue, handle, ensure_ascii=False, indent=2)
                handle.write("\n")
    except (OSError, json.JSONDecodeError, ValueError, KeyError) as exc:
        raise SystemExit(str(exc))

    printable = {key: value for key, value in report.items() if key != "disagreements"}
    print(json.dumps(printable, indent=2, sort_keys=True))
    if args.report:
        print(f"Full report written to {args.report}")
    if args.disagreements_out:
        print(f"Adjudication queue written to {args.disagreements_out}")


if __name__ == "__main__":
    main()
