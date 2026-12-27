#!/usr/bin/env python3
"""Capture immutable HTTP source bytes and bind hashes/timestamps to candidate records.

Run from the repository root:
  python evaluation/capture_candidate_sources.py

Snapshots are local research artifacts. Keep them backed up; do not fabricate
captured_at values or overwrite an existing capture.
"""
from __future__ import annotations

import argparse
import hashlib
import ipaddress
import json
import re
import socket
import ssl
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable
from urllib.parse import urljoin, urlsplit

import httpx
import truststore

REDIRECT_STATUSES = {301, 302, 303, 307, 308}
MAX_REDIRECTS = 5


def validate_public_url(url: str) -> None:
    parsed = urlsplit(url)
    if parsed.scheme not in {"http", "https"} or not parsed.hostname:
        raise ValueError("source URL must be absolute HTTP(S)")
    if parsed.username or parsed.password:
        raise ValueError("credentials in source URLs are not allowed")
    host = parsed.hostname.rstrip(".")
    try:
        addresses = {item[4][0] for item in socket.getaddrinfo(host, parsed.port or (443 if parsed.scheme == "https" else 80), type=socket.SOCK_STREAM)}
    except OSError as exc:
        raise ValueError(f"DNS resolution failed for {host}: {exc}") from exc
    if not addresses:
        raise ValueError(f"no DNS addresses found for {host}")
    for address in addresses:
        ip = ipaddress.ip_address(address.split("%", 1)[0])
        if not ip.is_global:
            raise ValueError(f"non-public destination rejected: {host} resolves to {ip}")


def fetch_bytes(client: httpx.Client, url: str, max_bytes: int) -> tuple[bytes, dict[str, Any]]:
    current = url
    for _ in range(MAX_REDIRECTS + 1):
        validate_public_url(current)
        with client.stream("GET", current, follow_redirects=False) as response:
            if response.status_code in REDIRECT_STATUSES:
                location = response.headers.get("location")
                if not location:
                    raise ValueError("redirect response has no Location header")
                current = urljoin(current, location)
                continue
            response.raise_for_status()
            chunks: list[bytes] = []
            total = 0
            for chunk in response.iter_bytes():
                total += len(chunk)
                if total > max_bytes:
                    raise ValueError(f"source exceeds maximum capture size ({max_bytes} bytes)")
                chunks.append(chunk)
            body = b"".join(chunks)
            metadata = {
                "final_url": str(response.url),
                "http_status": response.status_code,
                "content_type": response.headers.get("content-type"),
                "content_length": len(body),
                "etag": response.headers.get("etag"),
                "last_modified": response.headers.get("last-modified"),
            }
            return body, metadata
    raise ValueError(f"too many redirects (maximum {MAX_REDIRECTS})")


def atomic_write(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        raise FileExistsError(f"refusing to overwrite existing capture: {path}")
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as handle:
        temporary = Path(handle.name)
        handle.write(data)
        handle.flush()
    temporary.replace(path)


def capture_candidate(
    candidate_path: Path,
    snapshot_root: Path,
    client: httpx.Client,
    *,
    max_bytes: int = 25_000_000,
    now: Callable[[], datetime] | None = None,
) -> dict[str, Any]:
    now = now or (lambda: datetime.now(timezone.utc))
    candidate = json.loads(candidate_path.read_text(encoding="utf-8"))
    candidate_id = candidate.get("id")
    if not isinstance(candidate_id, str) or not re.fullmatch(r"[A-Za-z0-9._-]+", candidate_id):
        raise ValueError("candidate id contains unsafe path characters")
    captured, skipped, failures = 0, 0, []
    for source in candidate.get("evidence_snapshot", []):
        source_id = source.get("source_id")
        if not isinstance(source_id, str) or not re.fullmatch(r"[A-Za-z0-9._-]+", source_id):
            failures.append({"source_id": source_id, "error": "invalid source_id"})
            continue
        if source.get("captured_at") and source.get("snapshot_sha256") and source.get("snapshot_path"):
            skipped += 1
            continue
        if source.get("captured_at") or source.get("snapshot_sha256") or source.get("snapshot_path"):
            failures.append({"source_id": source_id, "error": "partial capture metadata; reconcile manually"})
            continue
        body_path = snapshot_root / candidate_id / f"{source_id}.bin"
        metadata_path = snapshot_root / candidate_id / f"{source_id}.json"
        try:
            body, metadata = fetch_bytes(client, source["url"], max_bytes)
            captured_at = now().astimezone(timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z")
            digest = hashlib.sha256(body).hexdigest()
            relative_body = body_path.as_posix()
            sidecar = {
                "schema_version": "verityx_source_capture_v1",
                "candidate_id": candidate_id,
                "source_id": source_id,
                "captured_at": captured_at,
                "sha256": digest,
                "snapshot_path": relative_body,
                **metadata,
            }
            atomic_write(body_path, body)
            atomic_write(metadata_path, (json.dumps(sidecar, indent=2, ensure_ascii=False) + "\n").encode("utf-8"))
            source["captured_at"] = captured_at
            source["snapshot_sha256"] = digest
            source["snapshot_path"] = relative_body
            captured += 1
            candidate_path.write_text(json.dumps(candidate, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        except Exception as exc:  # preserve successful captures; report per-source failures
            failures.append({"source_id": source_id, "error": str(exc)})
    return {"candidate_id": candidate_id, "captured": captured, "skipped": skipped, "failures": failures}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, default=Path("evaluation/drafts/candidates"))
    parser.add_argument("--snapshot-dir", type=Path, default=Path("evaluation/source_snapshots"))
    parser.add_argument("--timeout", type=float, default=30.0)
    parser.add_argument("--max-bytes", type=int, default=25_000_000)
    args = parser.parse_args()
    if args.timeout <= 0 or args.max_bytes <= 0:
        parser.error("--timeout and --max-bytes must be positive")
    reports = []
    # Use the operating system trust store. TLS verification remains enabled.
    tls_context = truststore.SSLContext(ssl.PROTOCOL_TLS_CLIENT)
    with httpx.Client(timeout=args.timeout, follow_redirects=False, trust_env=False, verify=tls_context, headers={"User-Agent": "VerityX-Research-Source-Capture/1.0"}) as client:
        for candidate_path in sorted(args.directory.glob("*.json")):
            try:
                reports.append(capture_candidate(candidate_path, args.snapshot_dir, client, max_bytes=args.max_bytes))
            except Exception as exc:
                reports.append({"file": candidate_path.name, "error": str(exc)})
    print(json.dumps({"candidate_count": len(reports), "reports": reports}, indent=2, ensure_ascii=False))
    if any(report.get("failures") or report.get("error") for report in reports):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
