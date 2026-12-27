#!/usr/bin/env python3
"""Verify candidate snapshot bytes, sidecars, timestamps, hashes, and quoted passages."""
from __future__ import annotations

import argparse
import hashlib
import difflib
from collections import Counter
import html
import json
import re
import sys
import unicodedata
from html.parser import HTMLParser
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


class VisibleTextParser(HTMLParser):
    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.parts: list[str] = []
        self.hidden_depth = 0

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag.casefold() in {"script", "style", "noscript"}:
            self.hidden_depth += 1

    def handle_endtag(self, tag: str) -> None:
        if tag.casefold() in {"script", "style", "noscript"} and self.hidden_depth:
            self.hidden_depth -= 1

    def handle_data(self, data: str) -> None:
        if not self.hidden_depth:
            self.parts.append(data)


def normalize_text(value: str) -> str:
    """Normalize layout/Unicode noise without changing lexical evidence."""
    value = unicodedata.normalize("NFKC", html.unescape(value))
    value = value.replace("\u00ad", "")
    value = re.sub(r"(?<=\w)-[ \t]*\r?\n[ \t]*(?=\w)", "", value)
    value = re.sub(r"[\u200b\u200c\u200d\ufeff]", "", value)
    return re.sub(r"\s+", " ", value).strip()

def normalize_lexical_text(value: str) -> str:
    """Normalize typography while preserving word order and numeric separators.

    This fallback tolerates case, punctuation, HTML/PDF spacing, and ordinal
    layout differences. Numeric separators remain significant (e.g. 3,459
    is not treated as 3459 or 3.459).
    """
    value = normalize_text(value).casefold()
    value = re.sub(r"(?<=\d)\s+(?=(?:st|nd|rd|th)\b)", "", value)
    tokens = re.findall(r"\d+(?:[.,]\d+)*|[^\W\d_]+", value, flags=re.UNICODE)
    return " ".join(tokens)


def contains_lexical_passage(passage: str, extracted: str) -> tuple[bool, str]:
    """Return exact or typography-normalized contiguous passage match."""
    if normalize_text(passage) in extracted:
        return True, "exact"
    target = normalize_lexical_text(passage)
    source = normalize_lexical_text(extracted)
    if target and f" {target} " in f" {source} ":
        return True, "lexical_normalized"
    return False, "none"


def closest_text_matches(passage: str, extracted: str, limit: int = 3) -> list[dict[str, Any]]:
    """Return bounded diagnostic excerpts only; approximate matches never verify evidence."""
    target_tokens = normalize_text(passage).split()
    source_tokens = normalize_text(extracted).split()
    if not target_tokens or not source_tokens:
        return []
    width = len(target_tokens)
    low = max(1, width - max(3, width // 5))
    high = min(len(source_tokens), width + max(3, width // 5))

    # Anchor on the rarest exact target tokens. This avoids a quadratic scan of
    # very large PDFs while still finding likely locations when one word differs.
    frequencies = Counter(source_tokens)
    anchor_indices = sorted(range(len(target_tokens)), key=lambda i: frequencies[target_tokens[i]])[:3]
    starts: set[int] = set()
    for index in anchor_indices:
        token = target_tokens[index]
        for position, item in enumerate(source_tokens):
            if item == token:
                starts.add(max(0, position - index))
                if len(starts) >= 500:
                    break
        if len(starts) >= 500:
            break

    candidates: list[tuple[float, int, int]] = []
    for start in starts:
        for size in {low, width, high}:
            end = min(len(source_tokens), start + size)
            if end <= start:
                continue
            score = difflib.SequenceMatcher(
                None, target_tokens, source_tokens[start:end], autojunk=False
            ).ratio()
            if score >= 0.45:
                candidates.append((score, start, end))
    candidates.sort(reverse=True)
    results: list[dict[str, Any]] = []
    seen: list[tuple[int, int]] = []
    for score, start, end in candidates:
        if any(not (end <= a or start >= b) for a, b in seen):
            continue
        seen.append((start, end))
        excerpt = " ".join(source_tokens[max(0, start - 8):min(len(source_tokens), end + 8)])
        results.append({"similarity": round(score, 3), "excerpt": excerpt[:400]})
        if len(results) >= limit:
            break
    return results

def extract_text(body: bytes, content_type: str | None) -> tuple[str | None, str | None]:
    kind = (content_type or "").split(";", 1)[0].strip().casefold()
    if kind == "application/pdf" or body.startswith(b"%PDF-"):
        try:
            from pypdf import PdfReader
            import io
            reader = PdfReader(io.BytesIO(body), strict=False)
            return normalize_text(" ".join(page.extract_text() or "" for page in reader.pages)), None
        except Exception as exc:
            return None, f"PDF text extraction failed: {exc}"
    if kind in {"text/html", "application/xhtml+xml"} or b"<html" in body[:2048].lower():
        try:
            parser = VisibleTextParser()
            parser.feed(body.decode("utf-8", errors="replace"))
            return normalize_text(" ".join(parser.parts)), None
        except Exception as exc:
            return None, f"HTML text extraction failed: {exc}"
    try:
        return normalize_text(body.decode("utf-8")), None
    except UnicodeDecodeError:
        return None, f"unsupported non-text content type: {kind or 'unknown'}"


def safe_snapshot_path(value: str, root: Path) -> Path:
    candidate = (ROOT / value).resolve()
    allowed_root = root.resolve()
    try:
        candidate.relative_to(allowed_root)
    except ValueError as exc:
        raise ValueError("snapshot path escapes the configured snapshot directory") from exc
    return candidate


def verify_source(source: dict[str, Any], candidate_id: str, snapshot_root: Path) -> dict[str, Any]:
    source_id = source.get("source_id")
    errors: list[str] = []
    warnings: list[str] = []
    required = ("captured_at", "snapshot_sha256", "snapshot_path")
    for key in required:
        if not source.get(key):
            errors.append(f"missing {key}")
    if errors:
        return {"source_id": source_id, "valid": False, "errors": errors, "warnings": warnings}
    try:
        body_path = safe_snapshot_path(source["snapshot_path"], snapshot_root)
        sidecar_path = body_path.with_suffix(".json")
        body = body_path.read_bytes()
        sidecar = json.loads(sidecar_path.read_text(encoding="utf-8"))
    except Exception as exc:
        return {"source_id": source_id, "valid": False, "errors": [f"cannot read snapshot/sidecar: {exc}"], "warnings": warnings}

    digest = hashlib.sha256(body).hexdigest()
    if digest != source["snapshot_sha256"]:
        errors.append("raw snapshot SHA-256 does not match candidate metadata")
    if sidecar.get("sha256") != digest:
        errors.append("sidecar SHA-256 does not match raw snapshot")
    if sidecar.get("captured_at") != source["captured_at"]:
        errors.append("sidecar captured_at does not match candidate metadata")
    if sidecar.get("candidate_id") != candidate_id or sidecar.get("source_id") != source_id:
        errors.append("sidecar candidate/source identity mismatch")
    if sidecar.get("snapshot_path") != source["snapshot_path"]:
        errors.append("sidecar snapshot_path does not match candidate metadata")
    if not isinstance(sidecar.get("http_status"), int) or not 200 <= sidecar["http_status"] < 300:
        errors.append("sidecar HTTP status is not a successful 2xx response")

    extracted, extraction_error = extract_text(body, sidecar.get("content_type"))
    passage_results = []
    passage_check_status = "verified"
    if extraction_error or extracted is None:
        passage_check_status = "unavailable"
        warnings.append(extraction_error or "captured bytes could not be text-extracted")
        errors.append("quoted passages were not verified; source cannot be marked valid")
    else:
        used_normalized_match = False
        for index, passage in enumerate(source.get("passages", [])):
            matched, match_mode = contains_lexical_passage(passage, extracted)
            result = {"index": index, "matched": matched, "match_mode": match_mode}
            if not matched:
                passage_check_status = "failed"
                result["closest_matches"] = closest_text_matches(passage, extracted)
                errors.append(f"passage[{index}] not found in captured source text")
            elif match_mode == "lexical_normalized":
                used_normalized_match = True
            passage_results.append(result)
        if passage_check_status != "failed" and used_normalized_match:
            passage_check_status = "verified_normalized"
            warnings.append(
                "one or more passages matched after case/punctuation/layout normalization; "
                "inspect original source before benchmark promotion"
            )

    return {
        "source_id": source_id,
        "valid": not errors,
        "errors": errors,
        "warnings": warnings,
        "passage_check_status": passage_check_status,
        "sha256": digest,
        "byte_count": len(body),
        "passages": passage_results,
    }


def verify_directory(candidate_dir: Path, snapshot_root: Path) -> dict[str, Any]:
    files = sorted(candidate_dir.glob("*.json"))
    reports = []
    for path in files:
        try:
            candidate = json.loads(path.read_text(encoding="utf-8"))
            candidate_id = candidate.get("id")
            sources = candidate.get("evidence_snapshot", [])
            if not isinstance(candidate_id, str) or not isinstance(sources, list):
                raise ValueError("candidate id/evidence_snapshot schema is invalid")
            source_reports = [verify_source(source, candidate_id, snapshot_root) for source in sources if isinstance(source, dict)]
            if len(source_reports) != len(sources):
                raise ValueError("evidence_snapshot contains a non-object source")
            reports.append({
                "file": path.name,
                "candidate_id": candidate_id,
                "valid": all(item["valid"] for item in source_reports),
                "source_count": len(source_reports),
                "verified_source_count": sum(item["valid"] for item in source_reports),
                "sources": source_reports,
            })
        except Exception as exc:
            reports.append({"file": path.name, "valid": False, "errors": [str(exc)]})
    return {
        "candidate_count": len(reports),
        "valid_candidate_count": sum(bool(item.get("valid")) for item in reports),
        "invalid_candidate_count": sum(not item.get("valid") for item in reports),
        "source_count": sum(item.get("source_count", 0) for item in reports),
        "verified_source_count": sum(item.get("verified_source_count", 0) for item in reports),
        "candidates": reports,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, default=Path("evaluation/drafts/candidates"))
    parser.add_argument("--snapshot-dir", type=Path, default=Path("evaluation/source_snapshots"))
    args = parser.parse_args()
    report = verify_directory(args.directory, args.snapshot_dir)
    print(json.dumps(report, indent=2, ensure_ascii=False))
    if report["invalid_candidate_count"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
