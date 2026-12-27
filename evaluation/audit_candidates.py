#!/usr/bin/env python3
"""Audit unlabeled case candidates before promotion into the research dataset."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

REQUIRED = {"schema_version", "id", "claim", "split", "gold_status", "annotation", "evidence_snapshot", "retrieval", "provenance"}
VALID_SPLITS = {"development", "validation", "test"}
MULTI_LABEL_SUFFIXES = {"co.uk", "org.uk", "gov.uk", "ac.uk", "com.au", "net.au", "org.au", "co.nz", "org.nz", "co.in", "org.in", "gov.in", "ac.in", "com.sg", "com.br", "co.jp"}


def registrable_domain(host: str) -> str:
    labels = host.lower().rstrip(".").removeprefix("www.").split(".")
    if len(labels) <= 2:
        return ".".join(labels)
    suffix2 = ".".join(labels[-2:])
    return ".".join(labels[-3:]) if suffix2 in MULTI_LABEL_SUFFIXES else suffix2


def audit_candidate(candidate: Any) -> dict[str, Any]:
    errors: list[str] = []
    warnings: list[str] = []
    if not isinstance(candidate, dict):
        return {"valid": False, "errors": ["candidate must be a JSON object"], "warnings": []}
    missing = sorted(REQUIRED - set(candidate))
    if missing:
        errors.append("missing fields: " + ", ".join(missing))
    if candidate.get("schema_version") != "verityx_unlabeled_case_candidate_v1":
        errors.append("unsupported schema_version")
    for field in ("id", "claim"):
        if not isinstance(candidate.get(field), str) or len(candidate[field].strip()) < (1 if field == "id" else 8):
            errors.append(f"{field} must be a non-empty string")
    if candidate.get("split") not in VALID_SPLITS:
        errors.append("split must be development, validation, or test")
    if candidate.get("gold_status") is not None or candidate.get("annotation") is not None:
        errors.append("candidate intake must remain unlabeled (gold_status and annotation must be null)")
    sources = candidate.get("evidence_snapshot")
    if not isinstance(sources, list) or not sources:
        errors.append("evidence_snapshot must be a non-empty array")
        sources = []
    ids: set[str] = set()
    domains: set[str] = set()
    registrable_domains: set[str] = set()
    missing_capture = 0
    for i, source in enumerate(sources):
        p = f"evidence_snapshot[{i}]"
        if not isinstance(source, dict):
            errors.append(f"{p} must be an object")
            continue
        sid, title, url, passages = source.get("source_id"), source.get("title"), source.get("url"), source.get("passages")
        if not isinstance(sid, str) or not sid.strip() or sid in ids:
            errors.append(f"{p}.source_id must be non-empty and unique")
        else:
            ids.add(sid)
        if not isinstance(title, str) or not title.strip():
            errors.append(f"{p}.title is required")
        if not isinstance(url, str) or urlsplit(url).scheme not in {"http", "https"} or not urlsplit(url).hostname:
            errors.append(f"{p}.url must be an absolute HTTP(S) URL")
        else:
            host = urlsplit(url).hostname.lower()
            domains.add(host.removeprefix("www."))
            registrable_domains.add(registrable_domain(host))
        if not isinstance(passages, list) or not passages or any(not isinstance(x, str) or not x.strip() for x in passages):
            errors.append(f"{p}.passages must contain non-empty exact text")
        if not source.get("captured_at"):
            missing_capture += 1
    if missing_capture:
        warnings.append(f"{missing_capture} source(s) lack captured_at; do not invent timestamps")
    if len(sources) > 1 and len(registrable_domains) == 1:
        warnings.append("all sources share one registrable-domain group; do not describe them as independent corroboration")
    retrieval = candidate.get("retrieval")
    if not isinstance(retrieval, dict):
        errors.append("retrieval must be an object")
    elif not isinstance(retrieval.get("provider"), str) or not retrieval["provider"].strip():
        errors.append("retrieval.provider is required")
    provenance = candidate.get("provenance")
    if not isinstance(provenance, dict) or not isinstance(provenance.get("origin"), str) or not provenance["origin"].strip():
        errors.append("provenance.origin is required")
    return {
        "id": candidate.get("id"),
        "valid": not errors,
        "errors": errors,
        "warnings": warnings,
        "source_count": len(sources),
        "unique_source_domains": len(domains),
        "unique_registrable_domains_heuristic": len(registrable_domains),
        "missing_capture_timestamps": missing_capture,
    }


def audit_directory(directory: Path) -> dict[str, Any]:
    files = sorted(directory.glob("*.json"))
    reports = []
    seen: set[str] = set()
    for path in files:
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            report = audit_candidate(data)
        except (OSError, json.JSONDecodeError) as exc:
            report = {"valid": False, "errors": [str(exc)], "warnings": []}
        report["file"] = path.name
        case_id = report.get("id")
        if isinstance(case_id, str):
            if case_id in seen:
                report["valid"] = False
                report["errors"].append("duplicate candidate id in intake directory")
            seen.add(case_id)
        reports.append(report)
    return {
        "candidate_count": len(files),
        "valid_count": sum(bool(x.get("valid")) for x in reports),
        "invalid_count": sum(not x.get("valid") for x in reports),
        "warning_count": sum(len(x.get("warnings", [])) for x in reports),
        "candidates": reports,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, nargs="?", default=Path("evaluation/drafts/candidates"))
    args = parser.parse_args()
    report = audit_directory(args.directory)
    print(json.dumps(report, indent=2, ensure_ascii=False))
    if report["invalid_count"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
