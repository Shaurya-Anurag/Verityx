import hashlib
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from evaluation.verify_candidate_captures import verify_directory, verify_source


class VerifyCandidateCapturesTests(unittest.TestCase):
    def write_capture(self, root: Path, *, body=b"<html><body>Official release date: October 9, 2026.</body></html>"):
        candidate_id = "candidate-001"
        source_id = "S1"
        relative = "evaluation/source_snapshots/candidate-001/S1.bin"
        body_path = root / relative
        body_path.parent.mkdir(parents=True)
        body_path.write_bytes(body)
        digest = hashlib.sha256(body).hexdigest()
        sidecar = {
            "schema_version": "verityx_source_capture_v1",
            "candidate_id": candidate_id,
            "source_id": source_id,
            "captured_at": "2026-12-28T12:00:00Z",
            "sha256": digest,
            "snapshot_path": relative,
            "http_status": 200,
            "content_type": "text/html; charset=utf-8",
        }
        body_path.with_suffix(".json").write_text(json.dumps(sidecar), encoding="utf-8")
        source = {
            "source_id": source_id,
            "captured_at": sidecar["captured_at"],
            "snapshot_sha256": digest,
            "snapshot_path": relative,
            "passages": ["Official release date: October 9, 2026."],
        }
        return candidate_id, source, body_path

    def test_verifies_hash_sidecar_timestamp_and_exact_passage(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            candidate_id, source, _ = self.write_capture(root)
            with patch("evaluation.verify_candidate_captures.ROOT", root):
                report = verify_source(source, candidate_id, root / "evaluation/source_snapshots")
            self.assertTrue(report["valid"], report)
            self.assertEqual(report["passages"], [{"index": 0, "matched": True}])

    def test_detects_raw_snapshot_tampering(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            candidate_id, source, body_path = self.write_capture(root)
            body_path.write_bytes(b"tampered")
            with patch("evaluation.verify_candidate_captures.ROOT", root):
                report = verify_source(source, candidate_id, root / "evaluation/source_snapshots")
            self.assertFalse(report["valid"])
            self.assertTrue(any("SHA-256" in error for error in report["errors"]))

    def test_detects_passage_not_present_in_captured_bytes(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            candidate_id, source, _ = self.write_capture(root)
            source["passages"] = ["This quotation is not in the captured source."]
            with patch("evaluation.verify_candidate_captures.ROOT", root):
                report = verify_source(source, candidate_id, root / "evaluation/source_snapshots")
            self.assertFalse(report["valid"])
            self.assertTrue(any("passage[0]" in error for error in report["errors"]))

    def test_directory_counts_verified_sources(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            candidate_id, source, _ = self.write_capture(root)
            candidate_dir = root / "evaluation/drafts/candidates"
            candidate_dir.mkdir(parents=True)
            (candidate_dir / "candidate.json").write_text(json.dumps({
                "id": candidate_id,
                "evidence_snapshot": [source],
            }), encoding="utf-8")
            with patch("evaluation.verify_candidate_captures.ROOT", root):
                report = verify_directory(candidate_dir, root / "evaluation/source_snapshots")
            self.assertEqual(report["candidate_count"], 1)
            self.assertEqual(report["verified_source_count"], 1)
            self.assertEqual(report["invalid_candidate_count"], 0)


if __name__ == "__main__":
    unittest.main()
