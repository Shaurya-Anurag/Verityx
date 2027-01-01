import copy
import json
import unittest
from pathlib import Path
from unittest.mock import patch

from evaluation.export_annotation_packet import build_annotation_packet
from evaluation.validate_annotation_packets import validate_annotation_packets


class AnnotationPacketValidationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        path = (
            Path(__file__).resolve().parents[1]
            / "datasets"
            / "temporal_pilot_v0.1.json"
        )
        cls.fixture = json.loads(path.read_text(encoding="utf-8"))

    def setUp(self):
        self.dataset = copy.deepcopy(self.fixture)
        self.packets = [
            build_annotation_packet(self.dataset, "reviewer_1"),
            build_annotation_packet(self.dataset, "reviewer_2"),
        ]
        self.snapshot_patch = patch(
            "evaluation.validate_annotation_packets.verify_source",
            return_value={"valid": True, "errors": [], "warnings": []},
        )
        self.snapshot_patch.start()
        self.addCleanup(self.snapshot_patch.stop)

    def validate(self, dataset=None, packets=None):
        return validate_annotation_packets(
            self.dataset if dataset is None else dataset,
            self.packets if packets is None else packets,
            Path("unused-snapshot-root"),
        )

    def test_exported_packets_validate_without_split(self):
        for packet in self.packets:
            self.assertNotIn("split", packet["cases"][0])
        report = self.validate()
        self.assertTrue(report["valid"], report["errors"])
        self.assertEqual(report["reviewer_count"], 2)
        self.assertEqual(report["snapshot_count"], 2)

    def test_split_leakage_is_rejected(self):
        packets = copy.deepcopy(self.packets)
        packets[0]["cases"][0]["split"] = self.dataset["cases"][0]["split"]
        report = self.validate(packets=packets)
        self.assertFalse(report["valid"])
        self.assertTrue(any("unexpected field: split" in e for e in report["errors"]))

    def test_modified_claim_is_rejected(self):
        packets = copy.deepcopy(self.packets)
        packets[0]["cases"][0]["claim"] += " Changed."
        report = self.validate(packets=packets)
        self.assertFalse(report["valid"])
        self.assertTrue(any("claim does not match" in e for e in report["errors"]))

    def test_modified_passage_is_rejected(self):
        packets = copy.deepcopy(self.packets)
        packets[0]["cases"][0]["evidence_snapshot"][0]["passages"][0] += " Changed."
        report = self.validate(packets=packets)
        self.assertFalse(report["valid"])
        self.assertTrue(any("evidence does not match" in e for e in report["errors"]))

    def test_unexpected_packet_field_is_rejected(self):
        packets = copy.deepcopy(self.packets)
        packets[0]["debug_payload"] = {"safe": True}
        report = self.validate(packets=packets)
        self.assertFalse(report["valid"])
        self.assertTrue(any("unexpected field: debug_payload" in e for e in report["errors"]))

    def test_unexpected_nested_source_field_is_rejected(self):
        packets = copy.deepcopy(self.packets)
        packets[0]["cases"][0]["evidence_snapshot"][0]["snapshot_path"] = "private/path"
        report = self.validate(packets=packets)
        self.assertFalse(report["valid"])
        self.assertTrue(any("unexpected field: snapshot_path" in e for e in report["errors"]))

    def test_nested_forbidden_annotation_field_is_rejected(self):
        packets = copy.deepcopy(self.packets)
        packets[0]["cases"][0]["evidence_snapshot"][0]["metadata"] = {
            "Gold_Status": "current"
        }
        report = self.validate(packets=packets)
        self.assertFalse(report["valid"])
        self.assertTrue(any("forbidden annotation field" in e for e in report["errors"]))

    def test_unhashable_case_id_is_rejected_without_crashing(self):
        packets = copy.deepcopy(self.packets)
        packets[0]["cases"][0]["id"] = ["not", "a", "string"]
        report = self.validate(packets=packets)
        self.assertFalse(report["valid"])
        self.assertTrue(any("case IDs or ordering" in e for e in report["errors"]))

    def test_snapshot_verifier_exception_is_reported_as_failure(self):
        with patch(
            "evaluation.validate_annotation_packets.verify_source",
            side_effect=RuntimeError("synthetic verifier failure"),
        ):
            report = self.validate()
        self.assertFalse(report["valid"])
        self.assertEqual(report["verified_snapshot_count"], 0)
        self.assertTrue(any("RuntimeError" in e for e in report["errors"]))

    def test_wrong_packet_count_is_rejected(self):
        report = self.validate(packets=self.packets[:1])
        self.assertFalse(report["valid"])
        self.assertIn("exactly two reviewer packets are required", report["errors"])


if __name__ == "__main__":
    unittest.main()
