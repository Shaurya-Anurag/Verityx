import json
import tempfile
import unittest
from pathlib import Path

from evaluation.audit_candidates import audit_candidate, audit_directory


def candidate():
    return {
        "schema_version": "verityx_unlabeled_case_candidate_v1",
        "id": "candidate-001",
        "claim": "A sufficiently detailed temporal claim.",
        "split": "development",
        "gold_status": None,
        "annotation": None,
        "evidence_snapshot": [
            {"source_id": "S1", "title": "Official page", "url": "https://example.org/a", "captured_at": None, "passages": ["Exact passage."]},
            {"source_id": "S2", "title": "Another official page", "url": "https://example.org/b", "captured_at": None, "passages": ["Another exact passage."]},
        ],
        "retrieval": {"provider": "manual"},
        "provenance": {"origin": "test"},
    }


class CandidateAuditTests(unittest.TestCase):
    def test_valid_unlabeled_candidate_warns_about_missing_capture_and_domain_diversity(self):
        report = audit_candidate(candidate())
        self.assertTrue(report["valid"])
        self.assertEqual(len(report["warnings"]), 2)

    def test_rejects_gold_label_leakage(self):
        item = candidate()
        item["gold_status"] = "current"
        self.assertFalse(audit_candidate(item)["valid"])

    def test_rejects_invalid_url_and_empty_passage(self):
        item = candidate()
        item["evidence_snapshot"][0]["url"] = "javascript:alert(1)"
        item["evidence_snapshot"][1]["passages"] = [""]
        report = audit_candidate(item)
        self.assertFalse(report["valid"])
        self.assertGreaterEqual(len(report["errors"]), 2)

    def test_directory_detects_duplicate_ids(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)
            for name in ("a.json", "b.json"):
                (path / name).write_text(json.dumps(candidate()), encoding="utf-8")
            report = audit_directory(path)
            self.assertEqual(report["candidate_count"], 2)
            self.assertEqual(report["invalid_count"], 1)

    def test_related_subdomains_are_not_counted_as_independent_domains(self):
        item = candidate()
        item["evidence_snapshot"][0]["url"] = "https://www.python.org/releases"
        item["evidence_snapshot"][1]["url"] = "https://peps.python.org/pep"
        report = audit_candidate(item)
        self.assertTrue(report["valid"])
        self.assertEqual(report["unique_source_domains"], 2)
        self.assertEqual(report["unique_registrable_domains_heuristic"], 1)
        self.assertTrue(any("registrable-domain" in warning for warning in report["warnings"]))


if __name__ == "__main__":
    unittest.main()
