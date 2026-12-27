#!/usr/bin/env python3
"""Convert a completed live analysis export into an unlabeled annotation-ready case draft."""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from datetime import datetime
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def build_case_draft(analysis: dict[str, Any], *, case_id: str, split: str = "development") -> dict[str, Any]:
    if not isinstance(analysis, dict):
        raise ValueError("analysis export must be a JSON object")
    if not isinstance(case_id, str) or not case_id.strip():
        raise ValueError("case_id must be non-empty")
    if split not in {"development", "validation", "test"}:
        raise ValueError("split must be development, validation, or test")
    if analysis.get("execution_status", "completed") != "completed":
        raise ValueError("provider-failed analyses cannot be promoted to annotation case drafts")
    claim = analysis.get("claim")
    if not isinstance(claim, str) or len(claim.strip()) < 8:
        raise ValueError("analysis claim must contain at least 8 characters")
    evidence = analysis.get("evidence")
    if not isinstance(evidence, list) or not evidence:
        raise ValueError("analysis must contain at least one evidence source")

    sources = []
    for index, source in enumerate(evidence, 1):
        if not isinstance(source, dict):
            raise ValueError(f"evidence source {index} must be an object")
        url = source.get("url")
        title = source.get("title")
        content = source.get("content")
        if not isinstance(url, str) or urlsplit(url).scheme not in {"http", "https"} or not urlsplit(url).hostname:
            raise ValueError(f"evidence source {index} has an invalid HTTP(S) URL")
        if not isinstance(title, str) or not title.strip():
            raise ValueError(f"evidence source {index} has no title")
        if not isinstance(content, str) or not content.strip():
            raise ValueError(f"evidence source {index} has no source passage")
        sources.append({
            "source_id": f"S{index}",
            "title": title.strip(),
            "url": url,
            "domain": source.get("source") or urlsplit(url).hostname,
            "captured_at": analysis.get("created_at"),
            "passages": [content.strip()],
        })

    audit = analysis.get("audit") if isinstance(analysis.get("audit"), dict) else {}
    retrieval = audit.get("retrieval")
    retrieval = retrieval if isinstance(retrieval, dict) else {}
    evidence_hash = hashlib.sha256(json.dumps(evidence, sort_keys=True, ensure_ascii=False).encode("utf-8")).hexdigest()
    recorded_hash = audit.get("evidence_sha256")
    if recorded_hash and recorded_hash != evidence_hash:
        raise ValueError("analysis evidence does not match its recorded evidence_sha256")
    return {
        "id": case_id.strip(),
        "split": split,
        "claim": claim.strip(),
        "evidence_snapshot": sources,
        "retrieval": {
            "provider": retrieval.get("provider", "unknown"),
            "query": retrieval.get("query", claim),
            "max_results": retrieval.get("max_results"),
            "retrieved_at": retrieval.get("retrieved_at", analysis.get("created_at")),
            "snapshot_sha256": evidence_hash,
        },
        "provenance": {
            "origin": "live_vertyx_analysis_export",
            "analysis_id": analysis.get("id"),
            "captured_at": analysis.get("created_at"),
            "assessment_method": analysis.get("method"),
            "execution_status": analysis.get("execution_status", "completed"),
            "note": "Unlabeled case draft. Independent annotation and adjudication are required before benchmark inclusion.",
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("analysis_json", type=Path, help="JSON export of GET /api/analyses/{id}")
    parser.add_argument("--case-id", required=True)
    parser.add_argument("--split", choices=("development", "validation", "test"), default="development")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    try:
        analysis = json.loads(args.analysis_json.read_text(encoding="utf-8"))
        draft = build_case_draft(analysis, case_id=args.case_id, split=args.split)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open("x", encoding="utf-8", newline="\n") as handle:
            json.dump(draft, handle, ensure_ascii=False, indent=2)
            handle.write("\n")
    except (OSError, json.JSONDecodeError, ValueError) as exc:
        raise SystemExit(str(exc))
    print(f"Wrote unlabeled case draft {draft['id']} with {len(draft['evidence_snapshot'])} sources.")
    print("This draft is not a benchmark case until independently annotated and adjudicated.")


if __name__ == "__main__":
    main()
