#!/usr/bin/env python3
"""Run reproducible source-grounded fact extraction against evidence snapshots.

This runner uses Ollama's native /api/chat endpoint. It keeps raw responses,
validated facts, execution/validation failures, and performance metadata in
JSONL. Existing output files are never overwritten.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import httpx

# Direct script execution places evaluation/ on sys.path, not the repository root.
REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
if str(REPOSITORY_ROOT) not in sys.path:
    sys.path.insert(0, str(REPOSITORY_ROOT))

from evaluation.fact_extraction import (
    FACT_EXTRACTION_JSON_SCHEMA,
    FACT_EXTRACTION_PROMPT_VERSION,
    build_fact_extraction_messages,
    build_fact_extraction_sources,
    validate_extracted_facts,
    FACT_EXTRACTION_SYSTEM,
    identify_focal_entity,
    filter_sources_to_focal_entity,
    canonicalize_controlled_fact_labels,
    canonicalize_focal_entity_subjects,
)
from evaluation.synthetic_fact_benchmark import validate_fact_dataset
from evaluation.dataset_manifest import dataset_sha256


class _InvalidModelResponse(ValueError):
    """The provider returned content that cannot be parsed as expected JSON."""


def extract_case(
    client: httpx.Client,
    case: dict[str, Any],
    *,
    endpoint: str,
    model: str,
    timeout_seconds: float,
    temperature: float,
    max_tokens: int,
) -> dict[str, Any]:
    """Extract and validate facts for one case; preserve failures as records."""
    started = time.perf_counter()
    sources = build_fact_extraction_sources(case)
    focal_entity = None
    filtered_sources = sources
    scope_error = None
    try:
        focal_entity = identify_focal_entity(case["claim"], sources)
        filtered_sources = filter_sources_to_focal_entity(sources, focal_entity)
        if not filtered_sources:
            raise ValueError("focal entity filtering removed every evidence passage")
    except ValueError as exc:
        scope_error = str(exc)
    messages = build_fact_extraction_messages(case["claim"], filtered_sources)
    record: dict[str, Any] = {
        "id": case["id"],
        "execution_status": "provider_error",
        "validation_status": "not_run",
        "model": model,
        "provider": "ollama_native",
        "endpoint": endpoint,
        "prompt_version": FACT_EXTRACTION_PROMPT_VERSION,
        "schema_version": "fact_extraction_schema_v1",
        "temperature": temperature,
        "max_tokens": max_tokens,
        "source_count": len(sources),
        "filtered_source_count": len(filtered_sources),
        "focal_entity": focal_entity,
        "scope_error": scope_error,
        "raw_response": None,
        "extracted_facts": None,
        "error_type": None,
        "error": None,
    }
    payload = {
        "model": model,
        "messages": messages,
        "format": FACT_EXTRACTION_JSON_SCHEMA,
        "think": False,
        "stream": False,
        "options": {"temperature": temperature, "num_predict": max_tokens},
    }
    try:
        response = client.post(endpoint, json=payload, timeout=timeout_seconds)
        response.raise_for_status()
    except (httpx.HTTPError, OSError) as exc:
        record.update(error_type="provider_error", error=f"{type(exc).__name__}: {exc}")
    else:
        try:
            try:
                body = response.json()
            except (ValueError, TypeError) as exc:
                raise _InvalidModelResponse(f"invalid Ollama response JSON: {exc}") from exc
            if not isinstance(body, dict):
                raise _InvalidModelResponse("Ollama response must be a JSON object")
            message = body.get("message")
            content = message.get("content") if isinstance(message, dict) else None
            record["raw_response"] = content
            record["ollama"] = {
                key: body.get(key)
                for key in (
                    "model", "created_at", "done_reason", "total_duration",
                    "load_duration", "prompt_eval_count", "prompt_eval_duration",
                    "eval_count", "eval_duration",
                )
                if key in body
            }
            if not isinstance(content, str) or not content.strip():
                raise _InvalidModelResponse("Ollama returned empty or non-text message.content")
            if body.get("done_reason") == "length":
                raise _InvalidModelResponse("generation truncated (done_reason=length)")
            try:
                parsed = json.loads(content)
            except (json.JSONDecodeError, TypeError) as exc:
                raise _InvalidModelResponse(f"{type(exc).__name__}: {exc}") from exc
            try:
                if scope_error:
                    raise ValueError(f"focal entity scope unresolved: {scope_error}")
                # Validate against the exact passages shown to the model. Using the unfiltered
                # source would allow quotes from excluded distractor passages to pass.
                validated = validate_extracted_facts(parsed, filtered_sources)
                validated["facts"] = canonicalize_controlled_fact_labels(
                    validated["facts"]
                )
                validated["facts"] = canonicalize_focal_entity_subjects(
                    validated["facts"], focal_entity
                )
            except Exception as exc:
                record.update(
                    execution_status="completed",
                    validation_status="failed",
                    error_type="validation_error",
                    error=f"{type(exc).__name__}: {exc}",
                )
            else:
                record.update(
                    execution_status="completed",
                    validation_status="passed",
                    extracted_facts=validated["facts"],
                )
        except _InvalidModelResponse as exc:
            record.update(
                execution_status="completed",
                validation_status="failed",
                error_type="invalid_response",
                error=str(exc),
            )
    record["latency_seconds"] = round(time.perf_counter() - started, 4)
    return record



def build_run_metadata(
    dataset: dict[str, Any], *, endpoint: str, model: str,
    timeout_seconds: float, temperature: float, max_tokens: int,
) -> dict[str, Any]:
    """Bind every prediction row to immutable data, code, prompt, and model settings."""
    try:
        git_commit = subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=REPOSITORY_ROOT,
            capture_output=True, text=True, check=True,
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        git_commit = None
    return {
        "schema_version": "verityx_fact_extraction_run_v1",
        "run_id": str(uuid.uuid4()),
        "started_at_utc": datetime.now(timezone.utc).isoformat(),
        "git_commit": git_commit,
        "dataset": {
            "dataset_id": dataset.get("dataset_id"),
            "version": dataset.get("version"),
            "status": dataset.get("status"),
            "case_count": len(dataset.get("cases", [])),
            "sha256": dataset_sha256(dataset),
        },
        "model": {
            "provider": "ollama_native",
            "name": model,
            "endpoint": endpoint,
            "temperature": temperature,
            "max_tokens": max_tokens,
            "timeout_seconds": timeout_seconds,
        },
        "prompt": {
            "version": FACT_EXTRACTION_PROMPT_VERSION,
            "sha256": hashlib.sha256(FACT_EXTRACTION_SYSTEM.encode("utf-8")).hexdigest(),
            "schema_version": "fact_extraction_schema_v1",
        },
        "postprocessing": {
            "policy_version": "quote_grounded_controlled_labels_v1+focal_subject_v1",
            "description": "Normalize controlled labels and event-phrase subjects only when the exact quote contains the focal entity and matching controlled event phrase.",
            "scope": "controlled synthetic vocabulary; fail-closed subject canonicalization; not a general-purpose ontology mapper",
        },
    }

def run_dataset(
    dataset: dict[str, Any],
    output: Path,
    *,
    endpoint: str,
    model: str,
    timeout_seconds: float = 300.0,
    temperature: float = 0.1,
    max_tokens: int = 700,
) -> list[dict[str, Any]]:
    if output.exists():
        raise FileExistsError(f"Refusing to overwrite existing run: {output}")
    if not endpoint.startswith(("http://", "https://")):
        raise ValueError("endpoint must be an HTTP(S) URL")
    if not model.strip():
        raise ValueError("model must be non-empty")
    if timeout_seconds <= 0 or not 0 <= temperature <= 2 or not 1 <= max_tokens <= 8192:
        raise ValueError("invalid timeout, temperature, or max_tokens")
    output.parent.mkdir(parents=True, exist_ok=True)
    run_metadata = build_run_metadata(
        dataset, endpoint=endpoint, model=model, timeout_seconds=timeout_seconds,
        temperature=temperature, max_tokens=max_tokens,
    )
    records = []
    # Exclusive create prevents accidental replacement of previous evidence.
    with output.open("x", encoding="utf-8", newline="\n") as handle:
        with httpx.Client() as client:
            for case in dataset["cases"]:
                record = extract_case(
                    client, case, endpoint=endpoint, model=model,
                    timeout_seconds=timeout_seconds, temperature=temperature,
                    max_tokens=max_tokens,
                )
                record["run_metadata"] = run_metadata
                records.append(record)
                handle.write(json.dumps(record, ensure_ascii=False) + "\n")
                handle.flush()
    completed = sum(row["execution_status"] == "completed" for row in records)
    passed = sum(row["validation_status"] == "passed" for row in records)
    print(
        f"Wrote {len(records)} records to {output}; completed={completed}; "
        f"grounding_passed={passed}; failures={len(records) - passed}"
    )
    return records


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--endpoint", default="http://localhost:11434/api/chat")
    parser.add_argument("--model", default="qwen3:4b")
    parser.add_argument("--timeout", type=float, default=300.0)
    parser.add_argument("--temperature", type=float, default=0.1)
    parser.add_argument("--max-tokens", type=int, default=700)
    parser.add_argument(
        "--allow-pilot", action="store_true",
        help="Permit development/pilot datasets; this does not make them benchmarks.",
    )
    args = parser.parse_args()
    dataset = json.loads(args.dataset.read_text(encoding="utf-8"))
    errors = validate_fact_dataset(dataset)
    if errors:
        raise SystemExit("Invalid dataset: " + "; ".join(errors))
    if dataset.get("status") != "frozen" and not args.allow_pilot:
        raise SystemExit("Dataset is not frozen. Pass --allow-pilot for development runs.")
    run_dataset(
        dataset, args.output, endpoint=args.endpoint, model=args.model,
        timeout_seconds=args.timeout, temperature=args.temperature,
        max_tokens=args.max_tokens,
    )


if __name__ == "__main__":
    main()
