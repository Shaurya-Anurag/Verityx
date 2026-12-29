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

    def test_pre_annotation_dataset_can_omit_gold_labels_and_rationales(self):
        data = copy.deepcopy(self.fixture)
        data["cases"][0].pop("gold_status")
        data["cases"][0].pop("annotation")
        self.assertEqual(validate_dataset(data, require_annotations=False), [])
        self.assertTrue(any("gold_status" in error for error in validate_dataset(data)))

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

    def test_frozen_dataset_cannot_be_faked_with_annotator_count_only(self):
        data = copy.deepcopy(self.fixture)
        data["status"] = "frozen"
        data["cases"][0]["annotation"]["annotator_count"] = 2
        errors = validate_dataset(data, require_reviewed=True)
        self.assertTrue(any("annotation_review metadata" in error for error in errors))
        self.assertTrue(any("independent_annotations" in error for error in errors))

    def test_frozen_dataset_requires_consensus_or_adjudication_to_match_gold(self):
        from evaluation.finalize_annotations import finalize_dataset
        from evaluation.dataset_manifest import dataset_sha256
        case_id = self.fixture["cases"][0]["id"]
        digest = dataset_sha256(self.fixture)
        first = {case_id: {"label": "contradicted", "rationale": "A", "dataset_sha256": digest}}
        second = {case_id: {"label": "current", "rationale": "B", "dataset_sha256": digest}}
        queue = {
            "dataset_sha256": digest,
            "cases": [{
                "id": case_id, "adjudicated_label": "contradicted",
                "adjudication_rationale": "Evidence supports contradiction.",
                "adjudicator_id": "reviewer_3",
            }],
        }
        reviewed = finalize_dataset(self.fixture, first, second, annotator_a="A", annotator_b="B", adjudication_queue=queue, freeze=True)
        reviewed["cases"][0]["gold_status"] = "current"
        errors = validate_dataset(reviewed, require_reviewed=True)
        self.assertTrue(any("disagreement must have an adjudicated label matching gold_status" in error for error in errors))

    def test_gold_fact_quote_must_be_verbatim_in_declared_source(self):
        data = copy.deepcopy(self.fixture)
        data["cases"][0]["annotation"]["gold_facts"][0]["quote"] = "Python was released yesterday."
        self.assertTrue(any("not a verbatim substring" in e for e in validate_dataset(data)))

    def test_gold_fact_must_reference_known_source(self):
        data = copy.deepcopy(self.fixture)
        data["cases"][0]["annotation"]["gold_facts"][0]["source_id"] = "UNKNOWN"
        self.assertTrue(any("unknown evidence source" in e for e in validate_dataset(data)))

    def test_annotator_count_must_be_positive_integer(self):
        data = copy.deepcopy(self.fixture)
        data["cases"][0]["annotation"]["annotator_count"] = True
        self.assertTrue(any("positive integer" in e for e in validate_dataset(data)))


    def test_non_string_status_is_rejected_without_crashing(self):
        data = copy.deepcopy(self.fixture)
        data["status"] = ["pilot_not_benchmark"]
        errors = validate_dataset(data)
        self.assertTrue(any("dataset.status" in error for error in errors))

    def test_non_string_split_is_rejected_without_crashing(self):
        data = copy.deepcopy(self.fixture)
        data["cases"][0]["split"] = {"value": "test"}
        errors = validate_dataset(data)
        self.assertTrue(any("cases[0].split" in error for error in errors))

    def test_non_string_gold_status_is_rejected_without_crashing(self):
        data = copy.deepcopy(self.fixture)
        data["cases"][0]["gold_status"] = ["current"]
        errors = validate_dataset(data)
        self.assertTrue(any("gold_status" in error for error in errors))

    def test_unknown_dataset_status_is_rejected(self):
        data = copy.deepcopy(self.fixture)
        data["status"] = "benchmark_ready"
        self.assertTrue(any("dataset.status" in e for e in validate_dataset(data)))

    def test_invalid_gold_label_is_rejected(self):
        data = copy.deepcopy(self.fixture)
        data["cases"][0]["gold_status"] = "probably_true"
        self.assertTrue(any("gold_status" in e for e in validate_dataset(data)))


if __name__ == "__main__":
    unittest.main()
