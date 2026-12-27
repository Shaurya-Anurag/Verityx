import json
import tempfile
import unittest
from pathlib import Path

from evaluation.build_annotation_dataset import build_annotation_dataset


class BuildAnnotationDatasetTests(unittest.TestCase):
    def test_builds_unlabeled_dataset_from_captured_candidates(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            candidate = {
                "id": "candidate-001",
                "claim": "The release occurred on October 9, 2026.",
                "split": "development",
                "gold_status": None,
                "annotation": None,
                "evidence_snapshot": [{
                    "source_id": "S1",
                    "title": "Official release page",
                    "url": "https://example.org/release",
                    "domain": "example.org",
                    "captured_at": "2026-12-28T12:00:00Z",
                    "snapshot_sha256": "a" * 64,
                    "snapshot_path": "evaluation/source_snapshots/candidate-001/S1.bin",
                    "passages": ["Release date: October 9, 2026."],
                }],
                "retrieval": {"provider": "manual_review", "query": "release date"},
                "provenance": {"origin": "test_fixture"},
            }
            (root / "candidate.json").write_text(json.dumps(candidate), encoding="utf-8")
            dataset = build_annotation_dataset(root)
            self.assertEqual(dataset["status"], "development")
            self.assertEqual(dataset["cases"][0]["id"], "candidate-001")
            self.assertNotIn("gold_status", dataset["cases"][0])
            self.assertNotIn("annotation", dataset["cases"][0])

    def test_rejects_candidate_without_capture_metadata(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            candidate = {
                "id": "candidate-001",
                "claim": "The release occurred on October 9, 2026.",
                "evidence_snapshot": [{
                    "source_id": "S1",
                    "title": "Official release page",
                    "url": "https://example.org/release",
                    "passages": ["Release date: October 9, 2026."],
                }],
                "provenance": {"origin": "test_fixture"},
            }
            (root / "candidate.json").write_text(json.dumps(candidate), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "missing captured"):
                build_annotation_dataset(root)

    def test_rejects_seed_labels(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            candidate = {
                "id": "candidate-001",
                "claim": "The release occurred on October 9, 2026.",
                "gold_status": "current",
                "evidence_snapshot": [],
                "provenance": {"origin": "test_fixture"},
            }
            (root / "candidate.json").write_text(json.dumps(candidate), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "remain unlabeled"):
                build_annotation_dataset(root)


if __name__ == "__main__":
    unittest.main()
