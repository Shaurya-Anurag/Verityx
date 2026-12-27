import unittest

from evaluation.create_case_draft import build_case_draft


class CreateCaseDraftTests(unittest.TestCase):
    def _analysis(self):
        evidence = [{
            "title": "Official source",
            "url": "https://example.org/releases",
            "source": "example.org",
            "content": "Version 2.0 was released on 2026-01-02.",
        }]
        import hashlib, json
        digest = hashlib.sha256(json.dumps(evidence, sort_keys=True, ensure_ascii=False).encode("utf-8")).hexdigest()
        return {
            "id": "analysis-1",
            "claim": "Version 2.0 was released on 2026-01-02.",
            "created_at": "2026-01-03T00:00:00+00:00",
            "method": "bifrost",
            "execution_status": "completed",
            "evidence": evidence,
            "audit": {
                "evidence_sha256": digest,
                "retrieval": {"provider": "tavily", "query": "version 2.0 release date", "max_results": 5, "retrieved_at": "2026-01-03T00:00:00+00:00"},
            },
        }

    def test_builds_unlabeled_draft_with_exact_source_passage(self):
        draft = build_case_draft(self._analysis(), case_id="case-001")
        self.assertEqual(draft["evidence_snapshot"][0]["passages"], ["Version 2.0 was released on 2026-01-02."])
        self.assertEqual(draft["retrieval"]["provider"], "tavily")
        self.assertNotIn("gold_status", draft)
        self.assertNotIn("annotation", draft)

    def test_rejects_provider_failed_analysis(self):
        analysis = self._analysis()
        analysis["execution_status"] = "provider_error"
        with self.assertRaisesRegex(ValueError, "provider-failed"):
            build_case_draft(analysis, case_id="case-001")

    def test_rejects_evidence_hash_mismatch(self):
        analysis = self._analysis()
        analysis["audit"]["evidence_sha256"] = "0" * 64
        with self.assertRaisesRegex(ValueError, "evidence_sha256"):
            build_case_draft(analysis, case_id="case-001")

    def test_rejects_invalid_source_url(self):
        analysis = self._analysis()
        analysis["evidence"][0]["url"] = "javascript:alert(1)"
        with self.assertRaisesRegex(ValueError, "HTTP"):
            build_case_draft(analysis, case_id="case-001")

    def test_malformed_retrieval_audit_does_not_crash(self):
        analysis = self._analysis()
        analysis["audit"]["retrieval"] = "unexpected"
        draft = build_case_draft(analysis, case_id="case-001")
        self.assertEqual(draft["retrieval"]["query"], analysis["claim"])

    def test_rejects_missing_source_passage(self):
        analysis = self._analysis()
        analysis["evidence"][0]["content"] = " "
        with self.assertRaisesRegex(ValueError, "passage"):
            build_case_draft(analysis, case_id="case-001")


if __name__ == "__main__":
    unittest.main()
