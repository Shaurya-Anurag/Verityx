import json
import tempfile
import unittest
from pathlib import Path

from evaluation.evaluate_annotations import (
    agreement_report, build_adjudication_queue, load_annotations,
)


def annotations(labels, rationale_prefix="reason"):
    return {
        f"case-{i}": {"label": label, "rationale": f"{rationale_prefix} {i}", "dataset_sha256": "a" * 64}
        for i, label in enumerate(labels)
    }


class AnnotationAgreementTests(unittest.TestCase):
    def test_perfect_agreement(self):
        rows = annotations(["current", "contradicted"])
        report = agreement_report(rows, rows)
        self.assertEqual(report["observed_agreement"], 1.0)
        self.assertEqual(report["cohen_kappa"], 1.0)
        self.assertEqual(report["disagreement_count"], 0)

    def test_same_annotator_identity_rejected(self):
        rows = annotations(["current"])
        with self.assertRaisesRegex(ValueError, "distinct"):
            agreement_report(rows, rows, annotator_a="reviewer", annotator_b="reviewer")

    def test_known_kappa_value(self):
        # 2/4 observed agreement; expected agreement is 1/2; kappa = 0.
        first = annotations(["current", "current", "contradicted", "contradicted"])
        second = annotations(["current", "contradicted", "current", "contradicted"])
        report = agreement_report(first, second)
        self.assertEqual(report["observed_agreement"], 0.5)
        self.assertEqual(report["expected_agreement_by_chance"], 0.5)
        self.assertEqual(report["cohen_kappa"], 0.0)

    def test_kappa_undefined_when_expected_agreement_is_one(self):
        first = annotations(["current", "current"])
        second = annotations(["current", "current"])
        report = agreement_report(first, second)
        self.assertIsNone(report["cohen_kappa"])
        self.assertEqual(report["kappa_status"], "undefined_perfect_marginal_agreement")

    def test_different_dataset_hashes_rejected(self):
        first = annotations(["current"])
        second = annotations(["current"])
        second["case-0"]["dataset_sha256"] = "b" * 64
        with self.assertRaisesRegex(ValueError, "identical dataset SHA-256"):
            agreement_report(first, second)

    def test_confusion_matrix_and_disagreements(self):
        first = annotations(["current", "contradicted"])
        second = annotations(["current", "potentially_stale"])
        report = agreement_report(first, second)
        self.assertEqual(report["confusion_matrix_rows_a_columns_b"]["contradicted"]["potentially_stale"], 1)
        self.assertEqual(report["disagreement_count"], 1)
        self.assertEqual(report["disagreements"][0]["id"], "case-1")

    def test_id_mismatch_rejected(self):
        with self.assertRaisesRegex(ValueError, "ID mismatch"):
            agreement_report(annotations(["current"]), {"other": {"label": "current", "rationale": "x"}})

    def test_annotation_loader_rejects_duplicates(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "annotations.jsonl"
            row = {"id": "x", "label": "current", "rationale": "supported", "dataset_sha256": "a" * 64}
            path.write_text(json.dumps(row) + "\n" + json.dumps(row) + "\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "duplicate"):
                load_annotations(path)

    def test_annotation_loader_rejects_invalid_label(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "annotations.jsonl"
            path.write_text(json.dumps({"id": "x", "label": "maybe", "rationale": "x", "dataset_sha256": "a" * 64}), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "invalid label"):
                load_annotations(path)

    def test_adjudication_queue_contains_only_disagreements_and_full_evidence(self):
        dataset_path = Path(__file__).resolve().parents[1] / "datasets" / "temporal_pilot_v0.1.json"
        dataset = json.loads(dataset_path.read_text(encoding="utf-8"))
        case = dataset["cases"][0]
        from evaluation.dataset_manifest import dataset_sha256
        digest = dataset_sha256(dataset)
        first = {
            case["id"]: {"label": "contradicted", "rationale": "A", "dataset_sha256": digest},
        }
        second = {
            case["id"]: {"label": "insufficient_evidence", "rationale": "B", "dataset_sha256": digest},
        }
        report = agreement_report(first, second)
        queue = build_adjudication_queue(dataset, report, first, second)
        self.assertEqual(queue["disagreement_count"], 1)
        self.assertEqual(queue["cases"][0]["id"], case["id"])
        self.assertEqual(queue["cases"][0]["evidence_snapshot"], case["evidence_snapshot"])
        self.assertIsNone(queue["cases"][0]["adjudicated_label"])

    def test_adjudication_queue_accepts_pre_annotation_dataset(self):
        dataset_path = Path(__file__).resolve().parents[1] / "datasets" / "temporal_pilot_v0.1.json"
        import copy
        dataset = copy.deepcopy(json.loads(dataset_path.read_text(encoding="utf-8")))
        for case in dataset["cases"]:
            case.pop("gold_status", None)
            case.pop("annotation", None)
        from evaluation.dataset_manifest import dataset_sha256
        digest = dataset_sha256(dataset)
        case_id = dataset["cases"][0]["id"]
        first = {case_id: {"label": "current", "rationale": "A", "dataset_sha256": digest}}
        second = {case_id: {"label": "contradicted", "rationale": "B", "dataset_sha256": digest}}
        queue = build_adjudication_queue(dataset, agreement_report(first, second), first, second)
        self.assertEqual(queue["disagreement_count"], 1)

    def test_adjudication_queue_rejects_different_dataset_snapshot(self):
        dataset_path = Path(__file__).resolve().parents[1] / "datasets" / "temporal_pilot_v0.1.json"
        dataset = json.loads(dataset_path.read_text(encoding="utf-8"))
        case_id = dataset["cases"][0]["id"]
        first = {case_id: {"label": "current", "rationale": "A", "dataset_sha256": "a" * 64}}
        second = {case_id: {"label": "current", "rationale": "B", "dataset_sha256": "a" * 64}}
        report = agreement_report(first, second)
        with self.assertRaisesRegex(ValueError, "dataset hash"):
            build_adjudication_queue(dataset, report, first, second)


if __name__ == "__main__":
    unittest.main()
