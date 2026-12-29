#!/usr/bin/env python3
"""Validate blinded annotation packets against a source dataset and snapshots."""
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
from evaluation.verify_candidate_captures import verify_source


PACKET_FIELDS = {
    "schema_version", "dataset", "annotator_id", "instructions", "cases"
}
METADATA_FIELDS = {"dataset_id", "version", "sha256", "case_count"}
CASE_FIELDS = {"id", "split", "claim", "evidence_snapshot"}
PUBLIC_SOURCE_FIELDS = {
    "source_id", "title", "url", "domain", "captured_at", "passages"
}
SCHEMA_VERSION = "verityx_blinded_annotation_packet_v1"
FORBIDDEN_FIELDS = {
    "gold_status", "gold_facts", "annotation", "rationale",
    "relation", "adjudication", "independent_annotations",
}


def _check_exact_keys(value: Any, expected: set[str], path: str) -> list[str]:
    if not isinstance(value, dict):
        return [f"{path} must be an object"]

    actual = set(value)
    errors = [
        f"{path} is missing required field: {key}"
        for key in sorted(expected - actual)
    ]
    errors.extend(
        f"{path} contains unexpected field: {key}"
        for key in sorted(actual - expected)
    )
    return errors


def _check_allowed_keys(value: Any, allowed: set[str], path: str) -> list[str]:
    if not isinstance(value, dict):
        return [f"{path} must be an object"]
    return [
        f"{path} contains unexpected field: {key}"
        for key in sorted(set(value) - allowed)
    ]


def _contains_forbidden_fields(value: Any, path: str = "$") -> list[str]:
    errors: list[str] = []
    if isinstance(value, dict):
        for key, child in value.items():
            if isinstance(key, str) and key.lower() in FORBIDDEN_FIELDS:
                errors.append(f"{path}.{key} exposes a forbidden annotation field")
            errors.extend(_contains_forbidden_fields(child, f"{path}.{key}"))
    elif isinstance(value, list):
        for index, child in enumerate(value):
            errors.extend(_contains_forbidden_fields(child, f"{path}[{index}]"))
    return errors


def _invalid_report(errors: list[str]) -> dict[str, Any]:
    return {
        "valid": False,
        "dataset_sha256": None,
        "case_count": 0,
        "reviewer_count": 0,
        "verified_snapshot_count": 0,
        "snapshot_count": 0,
        "reviewer_packets": [],
        "snapshot_checks": [],
        "errors": errors,
    }


def validate_annotation_packets(
    dataset: Any,
    packets: Any,
    snapshot_root: Path,
) -> dict[str, Any]:
    if not isinstance(dataset, dict):
        return _invalid_report(["dataset root must be an object"])

    dataset_errors = validate_dataset(dataset, require_annotations=False)
    if dataset_errors:
        return _invalid_report([f"dataset: {error}" for error in dataset_errors])

    expected_cases = dataset["cases"]
    expected_ids = [case["id"] for case in expected_cases]
    expected_hash = dataset_sha256(dataset)

    if not isinstance(packets, list) or len(packets) != 2:
        return _invalid_report(["exactly two reviewer packets are required"])

    errors: list[str] = []
    reviewer_ids: list[str] = []
    packet_reports: list[dict[str, Any]] = []

    for index, packet in enumerate(packets):
        prefix = f"packet[{index}]"
        if not isinstance(packet, dict):
            errors.append(f"{prefix} must be an object")
            continue

        errors.extend(_check_exact_keys(packet, PACKET_FIELDS, prefix))

        if packet.get("schema_version") != SCHEMA_VERSION:
            errors.append(f"{prefix} has an unsupported schema_version")

        annotator_id = packet.get("annotator_id")
        if not isinstance(annotator_id, str) or not annotator_id.strip():
            errors.append(f"{prefix} has an invalid annotator_id")
        else:
            reviewer_ids.append(annotator_id.strip())

        metadata = packet.get("dataset")
        errors.extend(_check_exact_keys(metadata, METADATA_FIELDS, f"{prefix}.dataset"))
        metadata_ok = isinstance(metadata, dict) and (
            metadata.get("dataset_id") == dataset["dataset_id"]
            and metadata.get("version") == dataset["version"]
            and metadata.get("sha256") == expected_hash
            and type(metadata.get("case_count")) is int
            and metadata.get("case_count") == len(expected_cases)
        )
        if not metadata_ok:
            errors.append(f"{prefix} dataset identity/hash/count mismatch")

        instructions = packet.get("instructions")
        if (
            not isinstance(instructions, list)
            or not instructions
            or any(not isinstance(item, str) or not item.strip() for item in instructions)
        ):
            errors.append(f"{prefix}.instructions must be a non-empty string array")

        cases = packet.get("cases")
        if not isinstance(cases, list):
            errors.append(f"{prefix}.cases must be an array")
            cases = []

        packet_ids = [
            case.get("id") if isinstance(case, dict) else None
            for case in cases
        ]
        packet_ids_valid = all(
            isinstance(case_id, str) and bool(case_id.strip())
            for case_id in packet_ids
        )
        if packet_ids_valid and len(packet_ids) != len(set(packet_ids)):
            errors.append(f"{prefix} contains duplicate case IDs")

        ids_match = packet_ids_valid and packet_ids == expected_ids
        if not ids_match:
            errors.append(f"{prefix} case IDs or ordering do not match dataset")

        content_ok = len(cases) == len(expected_cases)
        for case_index, (source_case, packet_case) in enumerate(
            zip(expected_cases, cases)
        ):
            cp = f"{prefix}.cases[{case_index}]"
            if not isinstance(packet_case, dict):
                errors.append(f"{cp} must be an object")
                content_ok = False
                continue

            errors.extend(_check_exact_keys(packet_case, CASE_FIELDS, cp))

            if packet_case.get("claim") != source_case["claim"]:
                errors.append(f"{cp} claim does not match source dataset")
                content_ok = False
            if packet_case.get("split") != source_case["split"]:
                errors.append(f"{cp} split does not match source dataset")
                content_ok = False

            actual_sources = packet_case.get("evidence_snapshot")
            if not isinstance(actual_sources, list):
                errors.append(f"{cp}.evidence_snapshot must be an array")
                content_ok = False
                continue

            expected_sources = [
                {
                    key: source[key]
                    for key in PUBLIC_SOURCE_FIELDS
                    if key in source
                }
                for source in source_case["evidence_snapshot"]
            ]

            for source_index, source in enumerate(actual_sources):
                errors.extend(_check_allowed_keys(
                    source,
                    PUBLIC_SOURCE_FIELDS,
                    f"{cp}.evidence_snapshot[{source_index}]",
                ))

            if actual_sources != expected_sources:
                errors.append(
                    f"{cp} evidence does not match the six annotation-facing fields"
                )
                content_ok = False

        leakage = _contains_forbidden_fields(packet)
        if leakage:
            errors.extend(f"{prefix}: {item}" for item in leakage)

        packet_reports.append({
            "annotator_id": annotator_id,
            "dataset_metadata_matches": metadata_ok,
            "case_ids_match": ids_match,
            "claims_and_evidence_match": content_ok,
            "blinding_valid": not leakage,
        })

    if len(reviewer_ids) != 2 or len(set(reviewer_ids)) != 2:
        errors.append("reviewer IDs must be distinct and non-empty")

    snapshot_reports: list[dict[str, Any]] = []
    for case in expected_cases:
        case_id = case["id"]
        for source in case["evidence_snapshot"]:
            try:
                report = verify_source(source, case_id, snapshot_root)
                if not isinstance(report, dict):
                    raise TypeError("snapshot verifier returned a non-object report")
            except Exception as exc:
                report = {
                    "source_id": source.get("source_id"),
                    "valid": False,
                    "errors": [
                        f"snapshot verification raised {type(exc).__name__}: {exc}"
                    ],
                    "warnings": [],
                }

            snapshot_reports.append({"case_id": case_id, **report})
            if report.get("valid") is not True:
                snapshot_errors = report.get("errors", ["invalid snapshot report"])
                if not isinstance(snapshot_errors, list):
                    snapshot_errors = ["snapshot verifier returned malformed errors"]
                errors.extend(
                    f"snapshot {case_id}/{source.get('source_id')}: {item}"
                    for item in snapshot_errors
                )

    return {
        "valid": not errors,
        "dataset_sha256": expected_hash,
        "case_count": len(expected_cases),
        "reviewer_count": len(reviewer_ids),
        "verified_snapshot_count": sum(
            item.get("valid") is True for item in snapshot_reports
        ),
        "snapshot_count": len(snapshot_reports),
        "reviewer_packets": packet_reports,
        "snapshot_checks": snapshot_reports,
        "errors": errors,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--packet", type=Path, action="append", required=True)
    parser.add_argument(
        "--snapshot-dir",
        type=Path,
        default=Path("evaluation/source_snapshots"),
    )
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()

    try:
        dataset = json.loads(args.dataset.read_text(encoding="utf-8"))
        packets = [
            json.loads(path.read_text(encoding="utf-8"))
            for path in args.packet
        ]
        report = validate_annotation_packets(dataset, packets, args.snapshot_dir)
    except (OSError, json.JSONDecodeError, ValueError) as exc:
        raise SystemExit(str(exc))

    rendered = json.dumps(report, indent=2, ensure_ascii=False)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open("x", encoding="utf-8", newline="\n") as handle:
            handle.write(rendered + "\n")
    print(rendered)

    if not report["valid"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
