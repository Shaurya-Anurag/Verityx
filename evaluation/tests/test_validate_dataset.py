import copy
import json
import unittest
from pathlib import Path

from evaluation.validate_dataset import validate_dataset


class DatasetValidationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        path = Path(__file__).resolve().parents[1] / "datasets" / "temporal_pilot_v0.1.json"
        cls.fixture = json.loads(path.read_text(encoding="utf-8"))

    def test_temporal_pilot_fixture_is_valid_as_a_pilot(self):
        self.assertEqual(validate_dataset(self.fixture), [])

    def test_duplicate_case_ids_are_rejected(self):
        data = copy.deepcopy(self.fixture)
        data["cases"].append(copy.deepcopy(data["cases"][0]))
        self.assertTrue(any("duplicate case id" in e for e in validate_dataset(data)))

    def test_missing_evidence_passages_are_rejected(self):
        data = copy.deepcopy(self.fixture)
        data["cases"][0]["evidence_snapshot"][0]["passages"] = []
        self.assertTrue(any("passages" in e for e in validate_dataset(data)))

    def test_unreviewed_pilot_cannot_be_declared_final(self):
        self.assertTrue(any("status='frozen'" in e for e in validate_dataset(self.fixture, require_reviewed=True)))

    def test_invalid_gold_label_is_rejected(self):
        data = copy.deepcopy(self.fixture)
        data["cases"][0]["gold_status"] = "probably_true"
        self.assertTrue(any("gold_status" in e for e in validate_dataset(data)))


if __name__ == "__main__":
    unittest.main()
