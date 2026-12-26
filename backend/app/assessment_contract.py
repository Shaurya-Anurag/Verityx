"""Strict validation for untrusted model-generated assessment payloads."""
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator


AssessmentStatus = Literal[
    "current",
    "potentially_stale",
    "contradicted",
    "insufficient_evidence",
]


class AssessmentPayload(BaseModel):
    """Validated assessment contract; never coerce malformed model output."""

    model_config = ConfigDict(strict=True, extra="forbid")

    status: AssessmentStatus
    summary: str = Field(min_length=1, max_length=4000)
    freshness_score: int | None = Field(default=None, ge=0, le=100)
    rationale: str = Field(default="", max_length=8000)

    @field_validator("summary")
    @classmethod
    def summary_must_not_be_blank(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("summary must not be blank")
        return value

    @field_validator("rationale")
    @classmethod
    def rationale_must_be_string_content(cls, value: str) -> str:
        return value.strip()


def validate_assessment_payload(value: object) -> dict:
    """Validate untrusted JSON-decoded model output and return canonical data."""
    return AssessmentPayload.model_validate(value, strict=True).model_dump()
