"""Context-preserving evidence passage preparation for VerityX assessments.

The preparer is deliberately conservative: it preserves complete source lines/table
rows, avoids splitting month abbreviations from dates, carries section headings,
and never truncates a selected passage mid-fact.
"""
from __future__ import annotations

import re
from typing import Any

_STOP_WORDS = {
    "the", "and", "for", "was", "were", "are", "is", "on", "in", "of",
    "to", "a", "an", "by", "as", "with", "that", "this", "it", "from",
    "has", "have", "had", "be", "been", "being", "its", "their",
}
_MONTHS = (
    "Jan", "Feb", "Mar", "Apr", "May", "Jun",
    "Jul", "Aug", "Sep", "Oct", "Nov", "Dec",
)
_MONTH_PATTERN = "|".join(_MONTHS)
_DATE_PATTERN = re.compile(
    rf"\b(?:19|20)\d{{2}}\b|\b(?:{_MONTH_PATTERN})[a-z]*\.?\s+\d{{1,2}}(?:,?\s+(?:19|20)\d{{2}})?",
    re.IGNORECASE,
)
_MILESTONE_PATTERN = re.compile(
    r"\b(?:development begins|development start|alpha|beta|release candidate|"
    r"final|stable|first released|release date|maintenance release|security release)\b",
    re.IGNORECASE,
)
_HEADING_PATTERN = re.compile(r"^#{1,6}\s+(.+)$")


def _terms(text: str) -> set[str]:
    return {
        token.lower()
        for token in re.findall(r"[a-zA-Z0-9.]+", text)
        if len(token) > 1
    } - _STOP_WORDS


def _split_complete_passages(content: str) -> list[tuple[str, str]]:
    """Return (section, passage) pairs without fragmenting dates or table rows."""
    passages: list[tuple[str, str]] = []
    section = ""
    for raw_line in content.splitlines():
        line = re.sub(r"\s+", " ", raw_line).strip()
        if not line:
            continue

        heading = _HEADING_PATTERN.match(line)
        if heading:
            section = heading.group(1).strip()
            continue

        # Markdown table rows and bullets are semantic units; do not sentence-split.
        if "|" in line or re.match(r"^(?:[-*+] |\d+[.)] )", line):
            passages.append((section, line))
            continue

        # Split only where a sentence-ending mark is followed by a likely sentence
        # start. In particular, "Oct. 7, 2025" stays intact because "7" is not
        # treated as a sentence start.
        parts = re.split(r"(?<=[.!?])\s+(?=[A-Z#*(])", line)
        for part in parts:
            part = part.strip()
            if part:
                passages.append((section, part))
    return passages


def compact_evidence_for_assessment(
    claim: str,
    evidence: list[dict[str, Any]],
    max_chars_per_source: int = 1400,
) -> list[dict[str, Any]]:
    """Select relevant complete passages while preserving event and source context.

    Ranking determines selection, but selected passages are emitted in original
    document order. Oversized passages are skipped rather than cut mid-sentence.
    """
    if max_chars_per_source < 1:
        raise ValueError("max_chars_per_source must be positive")

    claim_terms = _terms(claim)
    compact: list[dict[str, Any]] = []

    domain_counts: dict[str, int] = {}
    for source in evidence:
        raw_domain = str(source.get("source") or "").strip().lower()
        domain = raw_domain.removeprefix("www.") or "unknown"
        domain_counts[domain] = domain_counts.get(domain, 0) + 1

    for source_index, source in enumerate(evidence, 1):
        content = str(source.get("content") or "")
        candidates: list[tuple[int, int, str]] = []

        for position, (section, passage) in enumerate(_split_complete_passages(content)):
            contextual = f"{section}: {passage}" if section else passage
            passage_terms = _terms(contextual)
            overlap = len(claim_terms & passage_terms)
            dates = len(_DATE_PATTERN.findall(contextual))
            milestone = bool(_MILESTONE_PATTERN.search(contextual))
            # Dates and event labels matter, but lexical overlap remains necessary
            # to avoid filling the prompt with unrelated dates from the same page.
            score = overlap * 4 + dates * 2 + (3 if milestone else 0)
            if score > 0:
                candidates.append((score, position, contextual))

        ranked = sorted(candidates, key=lambda item: (-item[0], item[1]))
        selected_positions: set[int] = set()
        used_chars = 0
        for _, position, passage in ranked:
            if position in selected_positions:
                continue
            cost = len(passage)
            separator_cost = 1 if selected_positions else 0
            if used_chars + separator_cost + cost > max_chars_per_source:
                continue
            selected_positions.add(position)
            used_chars += separator_cost + cost

        # Preserve source order after relevance-based selection.
        selected = [
            passage
            for _, position, passage in candidates
            if position in selected_positions
        ]
        compact.append({
            "source_id": str(source.get("source_id") or f"S{source_index}")[:100],
            "title": str(source.get("title") or "Untitled source")[:240],
            "url": str(source.get("url") or "")[:1000],
            "domain": str(source.get("source") or "Unknown")[:200],
            "independence_group": (str(source.get("source") or "Unknown").strip().lower().removeprefix("www.") or "unknown"),
            "same_domain_source_count": domain_counts.get((str(source.get("source") or "").strip().lower().removeprefix("www.") or "unknown"), 1),
            "retrieval_score": source.get("score"),
            "published_date": source.get("published_date"),
            "captured_at": source.get("captured_at"),
            "relevant_passages": selected,
        })

    return compact
