"""Source-grounded atomic fact extraction contracts and deterministic validation.

This module does not perform model inference. It validates that every extracted
fact is traceable to a known evidence source and contains an exact quotation
from that source before facts can be passed to downstream adjudication.
"""
from __future__ import annotations

from typing import Any

from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator


class ExtractedFact(BaseModel):
    """One atomic, source-attributed proposition extracted from a passage."""

    model_config = ConfigDict(strict=True, extra="forbid")

    source_id: str = Field(min_length=1, max_length=80)
    subject: str = Field(min_length=1, max_length=500)
    event_type: str = Field(min_length=1, max_length=200)
    predicate: str = Field(min_length=1, max_length=200)
    value: str = Field(min_length=1, max_length=1000)
    quote: str = Field(min_length=1, max_length=2000)

    @field_validator("source_id", "subject", "event_type", "predicate", "value", "quote")
    @classmethod
    def reject_blank_strings(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("field must not be blank")
        return value


class FactExtractionPayload(BaseModel):
    """Strict top-level extraction response."""

    model_config = ConfigDict(strict=True, extra="forbid")

    facts: list[ExtractedFact] = Field(max_length=200)


def validate_extracted_facts(
    payload: object,
    sources: list[dict[str, str]],
) -> dict[str, Any]:
    """Validate schema, source attribution, and verbatim quote grounding.

    Each source must contain a unique non-empty source_id and its exact
    original text. Quotes are checked as literal substrings; no fuzzy
    matching or normalization is performed.
    """
    source_text: dict[str, str] = {}
    for source in sources:
        source_id = source.get("source_id", "")
        text = source.get("text", "")
        if not isinstance(source_id, str) or not source_id.strip():
            raise ValueError("each source requires a non-empty string source_id")
        if not isinstance(text, str) or not text:
            raise ValueError(f"source {source_id!r} requires non-empty text")
        if source_id in source_text:
            raise ValueError(f"duplicate source_id: {source_id}")
        source_text[source_id] = text

    validated = FactExtractionPayload.model_validate(payload, strict=True)
    seen: set[tuple[str, str, str, str, str]] = set()
    for index, fact in enumerate(validated.facts):
        if fact.source_id not in source_text:
            raise ValueError(
                f"facts[{index}] references unknown source_id {fact.source_id!r}"
            )
        if fact.quote not in source_text[fact.source_id]:
            raise ValueError(
                f"facts[{index}] quote is not an exact substring of source "
                f"{fact.source_id!r}"
            )
        identity = (
            fact.source_id,
            fact.subject,
            fact.event_type,
            fact.predicate,
            fact.value,
        )
        if identity in seen:
            raise ValueError(f"facts[{index}] duplicates an earlier fact")
        seen.add(identity)

    return validated.model_dump()


__all__ = [
    "ExtractedFact",
    "FactExtractionPayload",
    "ValidationError",
    "validate_extracted_facts",
]
