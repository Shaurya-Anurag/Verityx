import copy
import json
import tempfile
import unittest
from pathlib import Path

from evaluation.evaluate_temporal import evaluate_temporal_run, load_predictions


class TemporalEvaluationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        path = Path(__file__).resolve().parents[1] / "datasets" / "temporal_pilot_v0.1.json"
        cls.dataset = json.loads(path.read_text(encoding="utf-8"))
        cls.case_id = cls.dataset["cases"][0]["id"]

    def prediction(self, **overrides):
        row = {
            "id": self.case_id,
            "execution_status": "completed",
            "validation_status": "passed",
            "extracted_facts": [{
                "source_id": "S1", "subject": "Python 3.14.0",
                "event_type": "stable release", "predicate": "release date",
                "value": "Oct. 7, 2025", "quote": "Release date: Oct. 7, 2025.",
            }],
        }
        return {**row, **overrides}

    def test_successful_case_is_reported_as_completed(self):
        report = evaluate_temporal_run(self.dataset, {self.case_id: self.prediction()})
        self.assertEqual(report["execution"]["completed"], 1)
        self.assertEqual(report["reports"][0]["status"], "contradicted")

    def test_provider_failure_is_not_semantic_abstention(self):
        row = self.prediction(execution_status="provider_error", validation_status="not_run",
                              extracted_facts=None, error_type="provider_error")
        report = evaluate_temporal_run(self.dataset, {self.case_id: row})
        self.assertEqual(report["execution"]["provider_failures"], 1)
        self.assertEqual(report["reports"][0]["status"], None)
        self.assertEqual(report["reports"][0]["execution_status"], "provider_error")

    def test_validation_failure_is_unscored(self):
        row = self.prediction(validation_status="failed", extracted_facts=None,
                              error_type="validation_error")
        report = evaluate_temporal_run(self.dataset, {self.case_id: row})
        self.assertEqual(report["execution"]["validation_failures"], 1)
        self.assertIsNone(report["reports"][0]["status"])

    def test_missing_extracted_facts_is_validation_failure(self):
        row = self.prediction(extracted_facts=None)
        report = evaluate_temporal_run(self.dataset, {self.case_id: row})
        self.assertEqual(report["execution"]["validation_failures"], 1)

    def test_prediction_id_mismatch_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "ID mismatch"):
            evaluate_temporal_run(self.dataset, {"wrong-id": self.prediction()})

    def test_invalid_dataset_is_rejected(self):
        data = copy.deepcopy(self.dataset)
        data["cases"][0]["gold_status"] = "unknown"
        with self.assertRaisesRegex(ValueError, "invalid dataset"):
            evaluate_temporal_run(data, {self.case_id: self.prediction()})

    def test_prediction_loader_rejects_duplicate_ids(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "predictions.jsonl"
            row = json.dumps(self.prediction())
            path.write_text(row + "\\n" + row, encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "duplicate prediction id"):
                load_predictions(path)

    def test_prediction_loader_rejects_empty_file(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "empty.jsonl"
            path.write_text("\\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "no records"):
                load_predictions(path)


if __name__ == "__main__":
    unittest.main()
