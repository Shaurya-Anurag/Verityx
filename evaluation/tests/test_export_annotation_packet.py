import json
import unittest
from pathlib import Path

from evaluation.export_annotation_packet import build_annotation_packet


class AnnotationPacketTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        path = Path(__file__).resolve().parents[1] / "datasets" / "temporal_pilot_v0.1.json"
        cls.dataset = json.loads(path.read_text(encoding="utf-8"))

    def test_packet_excludes_gold_and_author_interpretation(self):
        packet = build_annotation_packet(self.dataset, "reviewer-02")
        serialized = json.dumps(packet["cases"])
        self.assertNotIn("gold_status", serialized)
        self.assertNotIn("gold_facts", serialized)
        self.assertNotIn("rationale", serialized)
        self.assertNotIn("relation", serialized)
        self.assertNotIn('"split"', serialized)
        self.assertNotIn("contradicted", serialized)
        self.assertEqual(packet["annotator_id"], "reviewer-02")
        self.assertEqual(len(packet["cases"]), 1)

    def test_packet_exports_pre_annotation_dataset_without_gold(self):
        import copy
        dataset = copy.deepcopy(self.dataset)
        for case in dataset["cases"]:
            case.pop("gold_status", None)
            case.pop("annotation", None)
        packet = build_annotation_packet(dataset, "reviewer-03")
        self.assertEqual(packet["dataset"]["case_count"], 1)
        serialized = json.dumps(packet["cases"])
        self.assertNotIn("gold_status", serialized)
        self.assertNotIn("annotation", serialized)
        self.assertNotIn('"split"', serialized)

    def test_packet_preserves_claim_and_source_passages(self):
        packet = build_annotation_packet(self.dataset, "reviewer-02")
        case = packet["cases"][0]
        self.assertEqual(case["claim"], self.dataset["cases"][0]["claim"])
        self.assertEqual(
            case["evidence_snapshot"][0]["passages"],
            self.dataset["cases"][0]["evidence_snapshot"][0]["passages"],
        )
        self.assertEqual(case["evidence_snapshot"][0]["source_id"], "S1")

    def test_packet_includes_dataset_hash_and_version(self):
        packet = build_annotation_packet(self.dataset, "reviewer-02")
        self.assertEqual(packet["dataset"]["case_count"], 1)
        self.assertEqual(packet["dataset"]["version"], self.dataset["version"])
        self.assertEqual(len(packet["dataset"]["sha256"]), 64)

    def test_packet_includes_annotation_guidance(self):
        packet = build_annotation_packet(self.dataset, "reviewer-02")
        instructions = " ".join(packet["instructions"]).lower()
        for required_topic in (
            "denominator",
            "precision",
            "confidence interval",
            "independent",
            "upstream",
            "insufficient evidence",
            "stable release",
            "commencement",
            "source_id",
            "exact quote",
        ):
            with self.subTest(topic=required_topic):
                self.assertIn(required_topic, instructions)

    def test_blank_annotator_id_rejected(self):
        with self.assertRaisesRegex(ValueError, "annotator_id"):
            build_annotation_packet(self.dataset, "  ")

    def test_invalid_dataset_rejected(self):
        with self.assertRaisesRegex(ValueError, "Invalid source dataset"):
            build_annotation_packet({"cases": []}, "reviewer-02")


if __name__ == "__main__":
    unittest.main()
