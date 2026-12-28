import json
import tempfile
import unittest
from pathlib import Path

from evaluation.compare_fact_runs import compare_fact_runs, load_fact_run
from evaluation.dataset_manifest import dataset_sha256
from evaluation.synthetic_fact_benchmark import build_synthetic_fact_dataset


class CompareFactRunsTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.dataset = build_synthetic_fact_dataset(count=10, seed=17)
        cls.digest = dataset_sha256(cls.dataset)

    def make_run(self, run_id, model, *, perfect):
        metadata = {
            "schema_version": "verityx_fact_extraction_run_v1",
            "run_id": run_id,
            "dataset": {"sha256": self.digest},
            "model": {"name": model},
        }
        rows = {}
        for case in self.dataset["cases"]:
            rows[case["id"]] = {
                "id": case["id"],
                "execution_status": "completed",
                "validation_status": "passed",
                "extracted_facts": case["annotation"]["gold_facts"] if perfect else [],
                "run_metadata": metadata,
            }
        return metadata, rows

    def test_paired_comparison_detects_perfect_run_improvement(self):
        run_a = self.make_run("small", "qwen3:1.7b", perfect=False)
        run_b = self.make_run("large", "qwen3:4b", perfect=True)
        report = compare_fact_runs(self.dataset, run_a, run_b, n_bootstrap=200, seed=4)
        self.assertEqual(report["paired_comparison"]["n"], 10)
        self.assertEqual(report["paired_comparison"]["wins_for_b"], 10)
        self.assertEqual(report["paired_comparison"]["mean_f1_delta_b_minus_a"], 1.0)

    def test_rejects_dataset_hash_mismatch(self):
        run_a = self.make_run("a", "a", perfect=True)
        run_b = self.make_run("b", "b", perfect=True)
        run_b[0]["dataset"]["sha256"] = "0" * 64
        with self.assertRaisesRegex(ValueError, "hash"):
            compare_fact_runs(self.dataset, run_a, run_b)

    def test_paired_sample_excludes_provider_failures(self):
        run_a = self.make_run("a", "a", perfect=True)
        run_b = self.make_run("b", "b", perfect=True)
        first_id = self.dataset["cases"][0]["id"]
        run_b[1][first_id]["execution_status"] = "provider_error"
        run_b[1][first_id]["validation_status"] = "not_run"
        run_b[1][first_id]["extracted_facts"] = None
        report = compare_fact_runs(self.dataset, run_a, run_b, n_bootstrap=200)
        self.assertEqual(report["paired_comparison"]["n"], 9)
        self.assertEqual(report["runs"][1]["metrics"]["execution"]["provider_failures"], 1)

    def test_load_run_rejects_inconsistent_metadata(self):
        metadata, rows = self.make_run("a", "model", perfect=True)
        first, second = list(rows.values())[:2]
        second = json.loads(json.dumps(second))
        second["run_metadata"]["run_id"] = "different"
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "run.jsonl"
            path.write_text(json.dumps(first) + "\n" + json.dumps(second), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "inconsistent run metadata"):
                load_fact_run(path)


if __name__ == "__main__":
    unittest.main()
