import copy
import json
import unittest
from pathlib import Path

from evaluation.dataset_manifest import dataset_sha256
from evaluation.evaluate_annotations import agreement_report
from evaluation.finalize_annotations import finalize_dataset


class FinalizeAnnotationsTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        path = Path(__file__).resolve().parents[1] / "datasets" / "temporal_pilot_v0.1.json"
        cls.dataset = json.loads(path.read_text(encoding="utf-8"))
        cls.case_id = cls.dataset["cases"][0]["id"]
        cls.digest = dataset_sha256(cls.dataset)

    def _pair(self, label_a="contradicted", label_b="contradicted"):
        first = {self.case_id: {"label": label_a, "rationale": "Annotator A rationale", "dataset_sha256": self.digest}}
        second = {self.case_id: {"label": label_b, "rationale": "Annotator B rationale", "dataset_sha256": self.digest}}
        return first, second

    def _queue(self, first, second, label="contradicted"):
        report = agreement_report(first, second, annotator_a="A", annotator_b="B")
        return {
            "schema_version": "verityx_adjudication_queue_v1",
            "dataset_id": self.dataset["dataset_id"],
            "dataset_version": self.dataset["version"],
            "dataset_sha256": self.digest,
            "disagreement_count": 1,
            "cases": [{
                "id": self.case_id,
                "adjudicated_label": label,
                "adjudication_rationale": "Third reviewer resolved the event-date distinction.",
                "adjudicator_id": "C",
            }],
        }

    def test_consensus_finalizes_without_adjudication_queue(self):
        first, second = self._pair()
        result = finalize_dataset(self.dataset, first, second, annotator_a="A", annotator_b="B")
        case = result["cases"][0]
        self.assertEqual(case["gold_status"], "contradicted")
        self.assertEqual(case["annotation"]["annotator_count"], 2)
        self.assertEqual(result["status"], "pilot_not_benchmark")
        self.assertEqual(case["annotation"]["independent_annotations"]["A"]["label"], "contradicted")

    def test_pre_annotation_dataset_can_be_finalized_without_seed_labels(self):
        import copy
        source = copy.deepcopy(self.dataset)
        for case in source["cases"]:
            case.pop("gold_status", None)
            case.pop("annotation", None)
        digest = dataset_sha256(source)
        first = {self.case_id: {"label": "contradicted", "rationale": "A", "dataset_sha256": digest}}
        second = {self.case_id: {"label": "contradicted", "rationale": "B", "dataset_sha256": digest}}
        result = finalize_dataset(source, first, second, annotator_a="A", annotator_b="B")
        self.assertEqual(result["cases"][0]["gold_status"], "contradicted")
        self.assertEqual(result["cases"][0]["annotation"]["annotator_count"], 2)

    def test_disagreement_requires_adjudication_queue(self):
        first, second = self._pair("contradicted", "current")
        with self.assertRaisesRegex(ValueError, "queue is required"):
            finalize_dataset(self.dataset, first, second, annotator_a="A", annotator_b="B")

    def test_adjudicated_label_is_applied_and_original_labels_preserved(self):
        first, second = self._pair("contradicted", "current")
        queue = self._queue(first, second, "insufficient_evidence")
        result = finalize_dataset(self.dataset, first, second, annotator_a="A", annotator_b="B", adjudication_queue=queue)
        annotation = result["cases"][0]["annotation"]
        self.assertEqual(result["cases"][0]["gold_status"], "insufficient_evidence")
        self.assertEqual(annotation["independent_annotations"]["A"]["label"], "contradicted")
        self.assertEqual(annotation["independent_annotations"]["B"]["label"], "current")
        self.assertEqual(annotation["adjudication"]["adjudicator_id"], "C")

    def test_freeze_requires_all_disagreements_resolved(self):
        first, second = self._pair()
        result = finalize_dataset(self.dataset, first, second, annotator_a="A", annotator_b="B", freeze=True)
        self.assertEqual(result["status"], "frozen")

    def test_freeze_rejects_unadjudicated_disagreement(self):
        first, second = self._pair("contradicted", "current")
        with self.assertRaisesRegex(ValueError, "queue is required"):
            finalize_dataset(self.dataset, first, second, annotator_a="A", annotator_b="B", freeze=True)

    def test_wrong_queue_dataset_hash_rejected(self):
        first, second = self._pair("contradicted", "current")
        queue = self._queue(first, second)
        queue["dataset_sha256"] = "0" * 64
        with self.assertRaisesRegex(ValueError, "hash"):
            finalize_dataset(self.dataset, first, second, annotator_a="A", annotator_b="B", adjudication_queue=queue)

    def test_duplicate_annotator_identity_rejected(self):
        first, second = self._pair()
        with self.assertRaisesRegex(ValueError, "distinct"):
            finalize_dataset(self.dataset, first, second, annotator_a="A", annotator_b="A")

    def test_source_dataset_is_not_mutated(self):
        source = copy.deepcopy(self.dataset)
        first, second = self._pair()
        finalize_dataset(source, first, second, annotator_a="A", annotator_b="B")
        self.assertEqual(source, self.dataset)


if __name__ == "__main__":
    unittest.main()
