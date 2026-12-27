import json
import tempfile
import unittest
from pathlib import Path

from evaluation.dataset_manifest import dataset_sha256
from evaluation.finalize_annotations import finalize_dataset
from evaluation.score_run import build_report, join_gold_and_predictions, load_predictions


class ScoreRunTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        path = Path(__file__).resolve().parents[1] / "datasets" / "temporal_pilot_v0.1.json"
        source_dataset = json.loads(path.read_text(encoding="utf-8"))
        cls.case_id = source_dataset["cases"][0]["id"]
        digest = dataset_sha256(source_dataset)
        first = {cls.case_id: {"label": "contradicted", "rationale": "A", "dataset_sha256": digest}}
        second = {cls.case_id: {"label": "contradicted", "rationale": "B", "dataset_sha256": digest}}
        cls.dataset = finalize_dataset(source_dataset, first, second, annotator_a="reviewer_a", annotator_b="reviewer_b", freeze=True)

    def test_final_scoring_rejects_unreviewed_dataset(self):
        data = json.loads(json.dumps(self.dataset))
        data["status"] = "pilot_not_benchmark"
        with self.assertRaisesRegex(ValueError, "not eligible"):
            join_gold_and_predictions(data, {self.case_id: "contradicted"})

    def test_prediction_id_mismatch_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "ID mismatch"):
            join_gold_and_predictions(self.dataset, {"wrong-id": "contradicted"})

    def test_join_keeps_gold_label_out_of_prediction_file(self):
        rows = join_gold_and_predictions(self.dataset, {self.case_id: "contradicted"})
        self.assertEqual(rows[0]["expected_status"], "contradicted")
        self.assertEqual(rows[0]["predicted_status"], "contradicted")

    def test_duplicate_prediction_ids_are_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "predictions.jsonl"
            row = {"id": "x", "predicted_status": "current"}
            path.write_text(json.dumps(row) + "\n" + json.dumps(row), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "Duplicate prediction"):
                load_predictions(path)

    def test_prediction_file_requires_nonempty_rows(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "empty.jsonl"
            path.write_text("\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "No predictions"):
                load_predictions(path)

    def test_provider_failure_is_not_scored_as_abstention(self):
        predictions = {
            self.case_id: {
                "id": self.case_id,
                "execution_status": "provider_error",
                "predicted_status": None,
                "error": "ReadTimeout",
            }
        }
        self.assertEqual(join_gold_and_predictions(self.dataset, predictions), [])
        report = build_report(self.dataset, predictions)
        self.assertEqual(report["execution"]["provider_failures"], 1)
        self.assertEqual(report["execution"]["provider_failure_rate"], 1.0)
        self.assertIsNone(report["semantic_metrics"])

    def test_completed_abstention_is_scored_as_semantic_prediction(self):
        predictions = {
            self.case_id: {
                "id": self.case_id,
                "execution_status": "completed",
                "predicted_status": "insufficient_evidence",
            }
        }
        report = build_report(self.dataset, predictions)
        self.assertEqual(report["execution"]["completed"], 1)
        self.assertEqual(report["execution"]["provider_failures"], 0)
        self.assertEqual(
            report["semantic_metrics"]["insufficient_evidence_prediction_rate"], 1.0
        )


if __name__ == "__main__":
    unittest.main()
