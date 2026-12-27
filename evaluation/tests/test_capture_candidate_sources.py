import hashlib
import json
import tempfile
import unittest
from datetime import datetime, timezone
from pathlib import Path
from unittest.mock import patch

from evaluation.capture_candidate_sources import capture_candidate, fetch_bytes, validate_public_url


class FakeResponse:
    def __init__(self, body=b"captured source", status=200, headers=None, url="https://example.org/source"):
        self.body = body
        self.status_code = status
        self.headers = headers or {"content-type": "text/html"}
        self.url = url

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False

    def iter_bytes(self):
        yield self.body

    def raise_for_status(self):
        if self.status_code >= 400:
            raise RuntimeError(f"HTTP {self.status_code}")


class FakeClient:
    def __init__(self, responses):
        self.responses = list(responses)
        self.calls = []

    def stream(self, method, url, follow_redirects=False):
        self.calls.append((method, url))
        return self.responses.pop(0)


class SourceCaptureTests(unittest.TestCase):
    @patch("evaluation.capture_candidate_sources.socket.getaddrinfo")
    def test_rejects_private_destination(self, resolver):
        resolver.return_value = [(None, None, None, None, ("127.0.0.1", 443))]
        with self.assertRaisesRegex(ValueError, "non-public destination"):
            validate_public_url("https://localhost/source")

    @patch("evaluation.capture_candidate_sources.socket.getaddrinfo")
    def test_fetches_and_hashes_bytes(self, resolver):
        resolver.return_value = [(None, None, None, None, ("93.184.216.34", 443))]
        client = FakeClient([FakeResponse(body=b"evidence")])
        body, metadata = fetch_bytes(client, "https://example.org/source", 100)
        self.assertEqual(body, b"evidence")
        self.assertEqual(metadata["content_length"], 8)

    @patch("evaluation.capture_candidate_sources.validate_public_url")
    def test_capture_writes_immutable_bytes_and_binds_timestamp_and_hash(self, validate):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            candidate_path = root / "candidate.json"
            candidate = {
                "id": "candidate-001",
                "evidence_snapshot": [
                    {"source_id": "S1", "url": "https://example.org/source", "captured_at": None}
                ],
            }
            candidate_path.write_text(json.dumps(candidate), encoding="utf-8")
            client = FakeClient([FakeResponse(body=b"exact source bytes")])
            fixed_now = lambda: datetime(2026, 12, 28, 12, 0, 0, tzinfo=timezone.utc)
            report = capture_candidate(candidate_path, root / "snapshots", client, now=fixed_now)
            updated = json.loads(candidate_path.read_text(encoding="utf-8"))
            source = updated["evidence_snapshot"][0]
            self.assertEqual(report["captured"], 1)
            self.assertEqual(source["captured_at"], "2026-12-28T12:00:00Z")
            self.assertEqual(source["snapshot_sha256"], hashlib.sha256(b"exact source bytes").hexdigest())
            self.assertEqual((root / source["snapshot_path"]).read_bytes(), b"exact source bytes")

    @patch("evaluation.capture_candidate_sources.validate_public_url")
    def test_refuses_to_overwrite_existing_snapshot(self, validate):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            candidate_path = root / "candidate.json"
            candidate_path.write_text(json.dumps({
                "id": "candidate-001",
                "evidence_snapshot": [{"source_id": "S1", "url": "https://example.org/source", "captured_at": None}],
            }), encoding="utf-8")
            snapshot = root / "snapshots" / "candidate-001" / "S1.bin"
            snapshot.parent.mkdir(parents=True)
            snapshot.write_bytes(b"original")
            client = FakeClient([FakeResponse()])
            report = capture_candidate(candidate_path, root / "snapshots", client)
            self.assertEqual(report["captured"], 0)
            self.assertEqual(len(report["failures"]), 1)
            self.assertEqual(snapshot.read_bytes(), b"original")


if __name__ == "__main__":
    unittest.main()
