#!/usr/bin/env python3
"""Audit dataset coverage, duplicate claims, source overlap and snapshot completeness."""
from __future__ import annotations

import argparse
import json
import re
import sys
from collections import Counter, defaultdict
from difflib import SequenceMatcher
from pathlib import Path
from typing import Any
from urllib.parse import parse_qsl, urlencode, urlsplit, urlunsplit

REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
if str(REPOSITORY_ROOT) not in sys.path:
    sys.path.insert(0, str(REPOSITORY_ROOT))

from evaluation.validate_dataset import LABELS, SPLITS, validate_dataset

_TRACKING_KEYS = {"fbclid", "gclid", "ref", "source"}
_STOP = {"a", "an", "the", "is", "was", "were", "on", "in", "of", "to", "for", "and", "or", "with"}


def normalize_claim(value: str) -> str:
    tokens = re.findall(r"[a-z0-9]+", value.casefold())
    return " ".join(token for token in tokens if token not in _STOP)


def canonical_url(value: str) -> str:
    parts = urlsplit(value.strip())
    host = (parts.hostname or "").casefold()
    if host.startswith("www."):
        host = host[4:]
    port = parts.port
    netloc = host if port is None or (parts.scheme == "https" and port == 443) or (parts.scheme == "http" and port == 80) else f"{host}:{port}"
    path = re.sub(r"/+", "/", parts.path or "/").rstrip("/") or "/"
    query = [(k, v) for k, v in parse_qsl(parts.query, keep_blank_values=True) if k.casefold() not in _TRACKING_KEYS and not k.casefold().startswith("utm_")]
    return urlunsplit((parts.scheme.casefold(), netloc, path, urlencode(sorted(query)), ""))


def audit_dataset(
    dataset: dict[str, Any],
    *,
    near_duplicate_threshold: float = 0.92,
    pre_annotation: bool = False,
) -> dict[str, Any]:
    errors = validate_dataset(dataset, require_annotations=not pre_annotation)
    if not 0.5 <= near_duplicate_threshold <= 1.0:
        raise ValueError("near_duplicate_threshold must be between 0.5 and 1.0")
    if errors:
        return {"valid": False, "validation_errors": errors, "findings": [], "summary": {}}

    cases = dataset["cases"]
    findings: list[dict[str, Any]] = []
    def add(severity: str, code: str, message: str, case_ids: list[str] | None = None) -> None:
        findings.append({"severity": severity, "code": code, "message": message, "case_ids": case_ids or []})

    split_counts = Counter(case["split"] for case in cases)
    label_counts = (
        Counter(case["gold_status"] for case in cases)
        if not pre_annotation
        else Counter({"unannotated": len(cases)})
    )
    normalized_claims: dict[str, list[dict[str, str]]] = defaultdict(list)
    canonical_sources: dict[str, list[dict[str, str]]] = defaultdict(list)
    domains: dict[str, set[str]] = defaultdict(set)
    missing_capture = []
    missing_retrieval = []
    source_count = 0

    for case in cases:
        case_id, split = case["id"], case["split"]
        normalized_claims[normalize_claim(case["claim"])].append({"id": case_id, "split": split})
        retrieval = case.get("retrieval")
        if not isinstance(retrieval, dict) or not retrieval.get("provider") or not retrieval.get("query"):
            missing_retrieval.append(case_id)
        for source in case["evidence_snapshot"]:
            source_count += 1
            url = canonical_url(source["url"])
            canonical_sources[url].append({"id": case_id, "split": split})
            host = urlsplit(url).hostname or ""
            domains[host].add(split)
            if not source.get("captured_at"):
                missing_capture.append(case_id)

    for normalized, entries in normalized_claims.items():
        if len(entries) > 1:
            ids = sorted({entry["id"] for entry in entries})
            splits = {entry["split"] for entry in entries}
            add("error" if len(splits) > 1 else "warning", "duplicate_claim", f"Normalized claim appears {len(entries)} times across {len(splits)} split(s).", ids)

    for url, entries in canonical_sources.items():
        unique_cases = sorted({entry["id"] for entry in entries})
        splits = {entry["split"] for entry in entries}
        if len(unique_cases) > 1 and len(splits) > 1:
            add("warning", "source_overlap_across_splits", f"Identical canonical source URL appears across {len(splits)} splits: {url}", unique_cases)

    case_items = [(case["id"], normalize_claim(case["claim"])) for case in cases]
    for index, (case_a, claim_a) in enumerate(case_items):
        for case_b, claim_b in case_items[index + 1:]:
            if not claim_a or not claim_b or claim_a == claim_b:
                continue
            similarity = SequenceMatcher(None, claim_a, claim_b).ratio()
            if similarity >= near_duplicate_threshold:
                add("warning", "near_duplicate_claim", f"Claim similarity {similarity:.3f} meets threshold {near_duplicate_threshold:.3f}; review manually.", [case_a, case_b])

    for host, splits in sorted(domains.items()):
        if len(splits) > 1:
            add("info", "domain_overlap_across_splits", f"Domain {host} appears in multiple splits; this is not automatically leakage, but inspect source dependence.", [])

    if missing_capture:
        add("warning", "missing_capture_timestamp", f"{len(set(missing_capture))} case(s) contain sources without captured_at timestamps.", sorted(set(missing_capture)))
    if missing_retrieval:
        add("warning", "missing_retrieval_metadata", f"{len(set(missing_retrieval))} case(s) lack retrieval provider/query metadata.", sorted(set(missing_retrieval)))

    severity_counts = Counter(item["severity"] for item in findings)
    return {
        "valid": True,
        "dataset": {"dataset_id": dataset["dataset_id"], "version": dataset["version"], "status": dataset["status"]},
        "summary": {
            "case_count": len(cases),
            "source_count": source_count,
            "split_counts": {split: split_counts[split] for split in sorted(SPLITS)},
            "label_counts": (
                {label: label_counts[label] for label in sorted(LABELS)}
                if not pre_annotation
                else {"unannotated": len(cases)}
            ),
            "unique_claim_count": len(normalized_claims),
            "unique_source_url_count": len(canonical_sources),
            "cases_missing_capture_timestamps": len(set(missing_capture)),
            "cases_missing_retrieval_metadata": len(set(missing_retrieval)),
            "finding_counts": {severity: severity_counts[severity] for severity in ("error", "warning", "info")},
        },
        "findings": findings,
        "limitations": [
            "Near-duplicate detection is lexical and requires human review; it does not establish semantic equivalence.",
            "Domain overlap is informational, not automatic leakage.",
            "A quality report cannot establish source truth, annotation correctness, or benchmark representativeness.",
        ],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--near-duplicate-threshold", type=float, default=0.92)
    parser.add_argument(
        "--pre-annotation",
        action="store_true",
        help="audit an unlabeled dataset before independent human annotation",
    )
    args = parser.parse_args()
    try:
        dataset = json.loads(args.dataset.read_text(encoding="utf-8"))
        report = audit_dataset(
            dataset,
            near_duplicate_threshold=args.near_duplicate_threshold,
            pre_annotation=args.pre_annotation,
        )
        if args.output:
            args.output.parent.mkdir(parents=True, exist_ok=True)
            with args.output.open("x", encoding="utf-8", newline="\n") as handle:
                json.dump(report, handle, ensure_ascii=False, indent=2)
                handle.write("\n")
    except (OSError, json.JSONDecodeError, ValueError) as exc:
        raise SystemExit(str(exc))
    print(json.dumps(report, indent=2, sort_keys=True))
    if not report["valid"] or report["summary"]["finding_counts"]["error"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
