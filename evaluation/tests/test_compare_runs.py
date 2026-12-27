import json
import tempfile
import unittest
from pathlib import Path

from evaluation.compare_runs import compare_runs, load_run
from evaluation.dataset_manifest import dataset_sha256


class CompareRunsTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        path = Path(__file__).resolve().parents[1] / "datasets" / "temporal_pilot_v0.1.json"
        cls.dataset = json.loads(path.read_text(encoding="utf-8"))
        cls.case = cls.dataset["cases"][0]
        cls.case_id = cls.case["id"]

    def _run(self, condition, predicted, *, status="completed", digest=None):
        metadata = {
            "schema_version": "verityx_experiment_run_v1",
            "run_id": condition,
            "git_commit": "abc123",
            "dataset": {"sha256": digest or dataset_sha256(self.dataset)},
            "experiment": {"condition": condition},
        }
        return metadata, {
            self.case_id: {
                "id": self.case_id,
                "execution_status": status,
                "predicted_status": predicted,
                "run_metadata": metadata,
            }
        }

    def test_comparison_reports_metrics_and_paired_delta(self):
        first = self._run("baseline", "insufficient_evidence")
        second = self._run("new_method", self.case["gold_status"])
        report = compare_runs(self.dataset, first, second, n_bootstrap=200)
        self.assertEqual(report["paired_comparison"]["n"], 1)
        self.assertEqual(report["paired_comparison"]["accuracy_delta_second_minus_first"], 1.0)
        self.assertEqual(report["runs"][1]["semantic_metrics"]["accuracy"], 1.0)

    def test_rejects_run_from_different_dataset_hash(self):
        first = self._run("a", "current", digest="0" * 64)
        second = self._run("b", "current")
        with self.assertRaisesRegex(ValueError, "hash"):
            compare_runs(self.dataset, first, second, n_bootstrap=100)

    def test_provider_failure_is_not_scored_as_abstention(self):
        first = self._run("a", None, status="provider_error")
        second = self._run("b", self.case["gold_status"])
        report = compare_runs(self.dataset, first, second, n_bootstrap=100)
        self.assertIsNone(report["runs"][0]["semantic_metrics"])
        self.assertEqual(report["runs"][0]["execution"]["provider_failures"], 1)
        self.assertEqual(report["paired_comparison"]["n"], 0)

    def test_load_run_rejects_inconsistent_metadata(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "run.jsonl"
            first = self._run("a", "current")[1][self.case_id]
            second = json.loads(json.dumps(first))
            second["id"] = "another"
            second["run_metadata"]["run_id"] = "different"
            path.write_text(json.dumps(first) + "\n" + json.dumps(second), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "inconsistent run metadata"):
                load_run(path)

    def test_load_run_requires_provenance(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "run.jsonl"
            path.write_text(json.dumps({"id": self.case_id, "execution_status": "completed", "predicted_status": "current"}), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "run_metadata"):
                load_run(path)

    def test_latency_summary_reports_distribution_and_missing_values(self):
        metadata = self._run("a", self.case["gold_status"])[0]
        rows = {
            "one": {"id": "one", "execution_status": "completed", "predicted_status": self.case["gold_status"], "latency_seconds": 1.0},
            "two": {"id": "two", "execution_status": "completed", "predicted_status": self.case["gold_status"], "latency_seconds": 3.0},
            "three": {"id": "three", "execution_status": "provider_error", "predicted_status": None},
        }
        from evaluation.compare_runs import _latency_summary
        summary = _latency_summary(rows)
        self.assertEqual(summary["n_with_latency"], 2)
        self.assertEqual(summary["missing_or_invalid"], 1)
        self.assertEqual(summary["mean_seconds"], 2.0)
        self.assertEqual(summary["median_seconds"], 2.0)
        self.assertEqual(summary["p95_seconds"], 3.0)

    def test_latency_summary_rejects_negative_and_non_finite_values(self):
        from evaluation.compare_runs import _latency_summary
        rows = {
            "a": {"latency_seconds": -1},
            "b": {"latency_seconds": float("nan")},
            "c": {"latency_seconds": "2"},
        }
        summary = _latency_summary(rows)
        self.assertEqual(summary["n_with_latency"], 0)
        self.assertEqual(summary["missing_or_invalid"], 3)
        self.assertIsNone(summary["mean_seconds"])


if __name__ == "__main__":
    unittest.main()
