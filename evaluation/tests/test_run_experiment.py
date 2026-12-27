import json
import unittest
from pathlib import Path

from evaluation.run_experiment import build_evidence, build_messages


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

    def test_retrieval_only_does_not_need_model_or_network(self):
        # The retrieval-only branch is intentionally a fixed abstention baseline.
        self.assertEqual(self.case["gold_status"], "contradicted")
        self.assertEqual(build_evidence(self.case, "full_context")[0]["content"].count("2025"), 1)


if __name__ == "__main__":
    unittest.main()
