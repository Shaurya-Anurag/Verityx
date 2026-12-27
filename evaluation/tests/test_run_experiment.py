import asyncio
import json
import unittest
import tempfile
from pathlib import Path

from evaluation.run_experiment import assess_case, build_evidence, build_messages, run


class ExperimentRunnerTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        path = Path(__file__).resolve().parents[1] / "datasets" / "temporal_pilot_v0.1.json"
        cls.case = json.loads(path.read_text(encoding="utf-8"))["cases"][0]

    def test_gold_label_never_enters_model_messages(self):
        evidence = build_evidence(self.case, "context_preserving")
        messages = build_messages(self.case, evidence)
        serialized = json.dumps(messages)
        self.assertNotIn("gold_status", serialized)
        self.assertNotIn("annotation", serialized)
        self.assertNotIn(self.case["annotation"]["rationale"], serialized)

    def test_full_context_preserves_snapshot_passages(self):
        evidence = build_evidence(self.case, "full_context")
        self.assertIn("Release date: Oct. 7, 2025.", evidence[0]["content"])

    def test_context_preserving_uses_preparation_module(self):
        evidence = build_evidence(self.case, "context_preserving")
        joined = json.dumps(evidence)
        self.assertIn("Oct. 7, 2025", joined)
        self.assertIn("3.14.0 final", joined)

    def test_experiment_runner_refuses_to_overwrite_existing_output(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "existing.jsonl"
            output.write_text("preserve this run\\n", encoding="utf-8")
            with self.assertRaisesRegex(FileExistsError, "Refusing to overwrite"):
                asyncio.run(run({"cases": [self.case]}, "retrieval_only", output, 1))
            self.assertEqual(output.read_text(encoding="utf-8"), "preserve this run\\n")

    def test_retrieval_only_is_a_completed_semantic_abstention(self):
        result = asyncio.run(
            assess_case(None, self.case, "retrieval_only", "", "", "", 700)
        )
        self.assertEqual(result["execution_status"], "completed")
        self.assertEqual(result["predicted_status"], "insufficient_evidence")
        self.assertIsNone(result["error"])
        self.assertEqual(result["latency_seconds"], 0.0)


if __name__ == "__main__":
    unittest.main()
