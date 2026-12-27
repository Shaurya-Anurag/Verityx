#!/usr/bin/env python3
"""Create or verify a SHA-256 manifest for an immutable evaluation dataset."""
from __future__ import annotations

import argparse
import hashlib
import hmac
import json
from pathlib import Path
from typing import Any

MANIFEST_VERSION = "verityx_dataset_manifest_v1"


def canonical_dataset_bytes(dataset: Any) -> bytes:
    """Serialize parsed JSON deterministically; whitespace/key order do not matter."""
    return json.dumps(
        dataset, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False
    ).encode("utf-8")


def dataset_sha256(dataset: Any) -> str:
    return hashlib.sha256(canonical_dataset_bytes(dataset)).hexdigest()


def build_manifest(dataset: Any, dataset_path: Path) -> dict[str, Any]:
    if not isinstance(dataset, dict) or not isinstance(dataset.get("cases"), list):
        raise ValueError("dataset must be an object containing a cases array")
    return {
        "manifest_version": MANIFEST_VERSION,
        "dataset_id": dataset.get("dataset_id"),
        "dataset_version": dataset.get("version"),
        "dataset_status": dataset.get("status"),
        "case_count": len(dataset["cases"]),
        "canonicalization": "UTF-8 JSON; sorted keys; compact separators; ensure_ascii=False",
        "sha256": dataset_sha256(dataset),
        "source_file": dataset_path.name,
    }


def verify_manifest(dataset: Any, manifest: Any) -> bool:
    if not isinstance(manifest, dict) or manifest.get("manifest_version") != MANIFEST_VERSION:
        return False
    expected = manifest.get("sha256")
    if not isinstance(expected, str) or len(expected) != 64:
        return False
    actual = dataset_sha256(dataset)
    return hmac.compare_digest(actual, expected)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--write", type=Path, help="Write a new manifest; refuses to overwrite")
    mode.add_argument("--verify", type=Path, help="Verify against an existing manifest")
    args = parser.parse_args()
    try:
        dataset = json.loads(args.dataset.read_text(encoding="utf-8"))
        if args.write:
            manifest = build_manifest(dataset, args.dataset)
            args.write.parent.mkdir(parents=True, exist_ok=True)
            with args.write.open("x", encoding="utf-8", newline="\\n") as handle:
                json.dump(manifest, handle, indent=2, sort_keys=True)
                handle.write("\\n")
            print(f"MANIFEST WRITTEN: sha256={manifest['sha256']} cases={manifest['case_count']}")
        else:
            manifest = json.loads(args.verify.read_text(encoding="utf-8"))
            if not verify_manifest(dataset, manifest):
                raise SystemExit("DATASET HASH MISMATCH: snapshot changed or manifest invalid")
            print(f"DATASET HASH VERIFIED: sha256={manifest['sha256']}")
    except (OSError, json.JSONDecodeError, ValueError) as exc:
        raise SystemExit(f"Could not process dataset manifest: {exc}") from exc


if __name__ == "__main__":
    main()
