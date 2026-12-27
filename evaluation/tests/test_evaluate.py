import json
import tempfile
import unittest
from pathlib import Path

from evaluation.evaluate import LABELS, bootstrap_confidence_intervals, evaluate, load_records


class EvaluationTests(unittest.TestCase):
    def test_four_class_metrics_and_confusion_matrix(self):
        rows = [
            {"id": "1", "expected_status": "contradicted", "predicted_status": "contradicted"},
            {"id": "2", "expected_status": "contradicted", "predicted_status": "insufficient_evidence"},
            {"id": "3", "expected_status": "current", "predicted_status": "current"},
            {"id": "4", "expected_status": "insufficient_evidence", "predicted_status": "insufficient_evidence"},
        ]
        report = evaluate(rows)
        self.assertEqual(report["n"], 4)
        self.assertEqual(report["accuracy"], 0.75)
        self.assertEqual(report["per_class"]["contradicted"]["recall"], 0.5)
        self.assertEqual(report["insufficient_evidence_prediction_rate"], 0.5)
        self.assertEqual(report["decisive_coverage"], 0.5)
        self.assertEqual(report["confusion_matrix"]["contradicted"]["insufficient_evidence"], 1)

    def test_all_abstentions_have_zero_decisive_coverage(self):
        rows = [
            {"id": "1", "expected_status": "contradicted", "predicted_status": "insufficient_evidence"}
        ]
        report = evaluate(rows)
        self.assertEqual(report["decisive_coverage"], 0.0)
        self.assertIsNone(report["accuracy_on_decisive_predictions"])

    def test_bootstrap_is_reproducible_for_fixed_seed(self):
        rows = [
            {"id": "1", "expected_status": "current", "predicted_status": "current"},
            {"id": "2", "expected_status": "contradicted", "predicted_status": "insufficient_evidence"},
            {"id": "3", "expected_status": "potentially_stale", "predicted_status": "potentially_stale"},
        ]
        first = bootstrap_confidence_intervals(rows, n_bootstrap=200, seed=7)
        second = bootstrap_confidence_intervals(rows, n_bootstrap=200, seed=7)
        self.assertEqual(first, second)
        self.assertEqual(first["replicates"], 200)
        self.assertLessEqual(first["accuracy"]["lower"], first["accuracy"]["upper"])

    def test_bootstrap_rejects_invalid_parameters(self):
        rows = [{"id": "1", "expected_status": "current", "predicted_status": "current"}]
        with self.assertRaisesRegex(ValueError, "at least 100"):
            bootstrap_confidence_intervals(rows, n_bootstrap=10)
        with self.assertRaisesRegex(ValueError, "confidence"):
            bootstrap_confidence_intervals(rows, confidence=1.0)

    def test_empty_records_rejected(self):
        with self.assertRaisesRegex(ValueError, "empty"):
            evaluate([])

    def test_non_object_jsonl_record_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "bad.jsonl"
            path.write_text('["not", "an", "object"]\n', encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "JSON object"):
                load_records(path)

    def test_duplicate_case_ids_rejected(self):
        rows = [
            {"id": "duplicate", "expected_status": "current", "predicted_status": "current"},
            {"id": "duplicate", "expected_status": "current", "predicted_status": "current"},
        ]
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "duplicate.jsonl"
            path.write_text("\n".join(json.dumps(row) for row in rows), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "duplicate case id"):
                load_records(path)

    def test_unknown_label_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "bad-label.jsonl"
            row = {"id": "1", "expected_status": "maybe", "predicted_status": "current"}
            path.write_text(json.dumps(row), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "invalid expected_status"):
                load_records(path)


if __name__ == "__main__":
    unittest.main()
