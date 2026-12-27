import json
import tempfile
import unittest
from pathlib import Path

from evaluation.score_run import join_gold_and_predictions, load_predictions


class ScoreRunTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        path = Path(__file__).resolve().parents[1] / "datasets" / "temporal_pilot_v0.1.json"
        cls.dataset = json.loads(path.read_text(encoding="utf-8"))
        cls.dataset["status"] = "frozen"
        cls.dataset["cases"][0]["annotation"]["annotator_count"] = 2

    def test_final_scoring_rejects_unreviewed_dataset(self):
        data = json.loads(json.dumps(self.dataset))
        data["status"] = "pilot_not_benchmark"
        with self.assertRaisesRegex(ValueError, "not eligible"):
            join_gold_and_predictions(data, {"temporal-python314-final-release-date-001": "contradicted"})

    def test_prediction_id_mismatch_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "ID mismatch"):
            join_gold_and_predictions(self.dataset, {"wrong-id": "contradicted"})

    def test_join_keeps_gold_label_out_of_prediction_file(self):
        case_id = self.dataset["cases"][0]["id"]
        rows = join_gold_and_predictions(self.dataset, {case_id: "contradicted"})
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


if __name__ == "__main__":
    unittest.main()
