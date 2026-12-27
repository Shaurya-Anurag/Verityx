"""Conservative deterministic adjudication for explicit temporal date claims.

Only compares a claim date with extracted facts that clearly refer to the same
subject and event family. Ambiguous dates, subjects, or event types abstain.
This is intentionally not a general natural-language inference engine.
"""
from __future__ import annotations
from datetime import date
import re
import unicodedata
from typing import Any

MONTHS = {name.lower(): number for number, name in enumerate(
    ("", "January", "February", "March", "April", "May", "June", "July",
     "August", "September", "October", "November", "December")) if name}
MONTHS.update({name[:3].lower(): number for name, number in list(MONTHS.items()) if len(name) > 3})
MONTHS["sept"] = 9

def parse_explicit_date(text: str) -> date | None:
    """Parse unambiguous ISO or English month-name dates; reject ambiguous forms."""
    if not isinstance(text, str):
        return None
    value = unicodedata.normalize("NFKC", text).strip()
    iso = re.search(r"(?<!\d)(\d{4})-(\d{2})-(\d{2})(?!\d)", value)
    if iso:
        try: return date(*(int(part) for part in iso.groups()))
        except ValueError: return None
    month = r"(January|February|March|April|May|June|July|August|September|October|November|December|Jan|Feb|Mar|Apr|Jun|Jul|Aug|Sep|Sept|Oct|Nov|Dec)"
    patterns = [
        rf"\b{month}\.?\s+(\d{{1,2}})(?:st|nd|rd|th)?[,]?\s+(\d{{4}})\b",
        rf"\b(\d{{1,2}})(?:st|nd|rd|th)?\s+{month}\.?[,]?\s+(\d{{4}})\b",
    ]
    match = re.search(patterns[0], value, flags=re.IGNORECASE)
    if match:
        mon, day, year = match.groups()
    else:
        match = re.search(patterns[1], value, flags=re.IGNORECASE)
        if not match: return None
        day, mon, year = match.groups()
    month_num = MONTHS.get(mon.lower().rstrip("."))
    if not month_num: return None
    try: return date(int(year), month_num, int(day))
    except ValueError: return None

def _norm(value: str) -> str:
    value = unicodedata.normalize("NFKC", value).casefold()
    return " ".join(re.sub(r"[^\w]+", " ", value).split())

def _event_family(value: str) -> str | None:
    """Classify event milestones conservatively; related milestones are not interchangeable."""
    tokens = set(_norm(value).split())
    if "development" in tokens:
        return "development"
    if "alpha" in tokens:
        return "alpha"
    if "beta" in tokens:
        return "beta"
    if tokens.intersection({"rc", "candidate"}) or "release candidate" in _norm(value):
        return "release_candidate"
    if "maintenance" in tokens:
        return "maintenance_release"
    if "security" in tokens:
        return "security_release"
    if tokens.intersection({"release", "released", "releases", "releasing", "final", "stable"}):
        return "release"
    return None

def _subject_matches(claim: str, subject: str) -> bool:
    claim_norm, subject_norm = _norm(claim), _norm(subject)
    return bool(subject_norm) and re.search(
        rf"(?<!\w){re.escape(subject_norm)}(?!\w)", claim_norm
    ) is not None

def adjudicate_temporal_claim(claim: str, facts: list[dict[str, Any]]) -> dict[str, Any]:
    """Return supported/contradicted/insufficient_evidence with an audit trail."""
    if not isinstance(claim, str) or not claim.strip():
        raise ValueError("claim must be a non-empty string")
    if not isinstance(facts, list):
        raise ValueError("facts must be a list of extracted fact objects")
    claim_date = parse_explicit_date(claim)
    if claim_date is None:
        return {"status":"insufficient_evidence","reason":"claim_date_unparsed",
                "claim_date":None,"matched_fact_indices":[]}
    claim_norm = _norm(claim)
    claim_family = _event_family(claim_norm)
    if claim_family is None or "release" not in claim_norm:
        return {"status":"insufficient_evidence","reason":"claim_event_ambiguous",
                "claim_date":claim_date.isoformat(),"matched_fact_indices":[]}
    candidates = []
    for index, fact in enumerate(facts):
        if not isinstance(fact, dict): continue
        subject = fact.get("subject")
        predicate = _norm(str(fact.get("predicate", "")))
        event_family = _event_family(str(fact.get("event_type", "")))
        if not isinstance(subject, str) or not _subject_matches(claim, subject):
            continue
        if "release" not in predicate or event_family != claim_family:
            continue
        fact_date = parse_explicit_date(str(fact.get("value", "")))
        if fact_date is None:
            fact_date = parse_explicit_date(str(fact.get("quote", "")))
        if fact_date is not None:
            candidates.append((index, fact_date))
    if not candidates:
        return {"status":"insufficient_evidence","reason":"no_unambiguous_matching_temporal_fact",
                "claim_date":claim_date.isoformat(),"matched_fact_indices":[]}
    distinct_dates = {item[1] for item in candidates}
    if len(distinct_dates) != 1:
        return {"status":"insufficient_evidence","reason":"conflicting_matching_facts",
                "claim_date":claim_date.isoformat(),
                "matched_fact_indices":[item[0] for item in candidates]}
    evidence_date = next(iter(distinct_dates))
    status = "supported" if evidence_date == claim_date else "contradicted"
    return {"status":status,"reason":"same_event_date_match" if status == "supported" else "same_event_date_mismatch",
            "claim_date":claim_date.isoformat(),"evidence_date":evidence_date.isoformat(),
            "matched_fact_indices":[item[0] for item in candidates]}

__all__ = ["parse_explicit_date", "adjudicate_temporal_claim"]
