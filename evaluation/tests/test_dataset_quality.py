import json
import unittest
from pathlib import Path

from evaluation.dataset_quality import audit_dataset, canonical_url, normalize_claim


class DatasetQualityTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        path = Path(__file__).resolve().parents[1] / "datasets" / "temporal_pilot_v0.1.json"
        cls.pilot = json.loads(path.read_text(encoding="utf-8"))

    def test_url_canonicalization_removes_tracking_and_fragment(self):
        self.assertEqual(
            canonical_url("https://www.example.com/a/?utm_source=x&b=2#section"),
            "https://example.com/a?b=2",
        )

    def test_claim_normalization(self):
        self.assertEqual(normalize_claim("The Python 3.14.0 WAS released!"), "python 3 14 0 released")

    def test_pilot_report_exposes_missing_capture_and_retrieval_limits(self):
        report = audit_dataset(self.pilot)
        self.assertTrue(report["valid"])
        self.assertEqual(report["summary"]["case_count"], 1)
        self.assertEqual(report["summary"]["source_count"], 2)
        self.assertEqual(report["summary"]["cases_missing_capture_timestamps"], 1)
        self.assertEqual(report["summary"]["cases_missing_retrieval_metadata"], 0)

    def test_duplicate_claim_across_splits_is_error(self):
        dataset = json.loads(json.dumps(self.pilot))
        duplicate = json.loads(json.dumps(dataset["cases"][0]))
        duplicate["id"] = "duplicate-case"
        duplicate["split"] = "test"
        dataset["cases"].append(duplicate)
        report = audit_dataset(dataset)
        self.assertGreater(report["summary"]["finding_counts"]["error"], 0)
        self.assertTrue(any(item["code"] == "duplicate_claim" for item in report["findings"]))

    def test_same_source_across_splits_is_reported(self):
        dataset = json.loads(json.dumps(self.pilot))
        duplicate = json.loads(json.dumps(dataset["cases"][0]))
        duplicate["id"] = "other-case"
        duplicate["claim"] = "A different claim with sufficiently many characters."
        duplicate["split"] = "test"
        dataset["cases"].append(duplicate)
        report = audit_dataset(dataset)
        self.assertTrue(any(item["code"] == "source_overlap_across_splits" for item in report["findings"]))

    def test_invalid_dataset_returns_validation_errors(self):
        report = audit_dataset({"cases": []})
        self.assertFalse(report["valid"])
        self.assertTrue(report["validation_errors"])

    def test_invalid_threshold_rejected(self):
        with self.assertRaisesRegex(ValueError, "threshold"):
            audit_dataset(self.pilot, near_duplicate_threshold=1.2)


if __name__ == "__main__":
    unittest.main()
