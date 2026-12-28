import unittest

from app.evidence import compact_evidence_for_assessment


class EvidencePreparationTests(unittest.TestCase):
    def test_month_abbreviation_does_not_split_date(self):
        evidence = [{
            "title": "Official release",
            "url": "https://www.python.org/downloads/release/python-3140",
            "source": "www.python.org",
            "content": "# Python 3.14.0\nRelease date: Oct. 7, 2025.\n",
        }]
        result = compact_evidence_for_assessment(
            "Python 3.14.0 was released on October 7, 2024.", evidence
        )
        passages = result[0]["relevant_passages"]
        self.assertTrue(any("Oct. 7, 2025" in passage for passage in passages))
        self.assertFalse(any(passage.endswith("Oct.") for passage in passages))

    def test_table_rows_remain_atomic_and_keep_version_date_binding(self):
        evidence = [{
            "title": "Release schedule",
            "url": "https://www.python.org/downloads",
            "source": "www.python.org",
            "content": (
                "| Version | First released | End of support |\n"
                "| 3.14 | 2025-10-07 | 2030-10 |\n"
                "| 3.13 | 2024-10-07 | 2029-10 |\n"
            ),
        }]
        result = compact_evidence_for_assessment(
            "Python 3.14 was first released on October 7, 2024.", evidence
        )
        passages = result[0]["relevant_passages"]
        self.assertTrue(any("3.14" in p and "2025-10-07" in p for p in passages))
        self.assertTrue(any("3.13" in p and "2024-10-07" in p for p in passages))

    def test_section_heading_is_attached_to_milestone_passage(self):
        evidence = [{
            "title": "PEP",
            "url": "https://peps.python.org/pep-0745",
            "source": "peps.python.org",
            "content": (
                "# 3.14.0 schedule\n"
                "- 3.14.0 alpha 1: Tuesday, 2024-10-15\n"
                "- 3.14.0 final: Tuesday, 2025-10-07\n"
            ),
        }]
        result = compact_evidence_for_assessment(
            "Python 3.14.0 final release date", evidence
        )
        passages = result[0]["relevant_passages"]
        self.assertTrue(all("3.14.0 schedule" in p for p in passages))
        self.assertTrue(any("alpha 1" in p and "2024-10-15" in p for p in passages))
        self.assertTrue(any("final" in p and "2025-10-07" in p for p in passages))

    def test_source_temporal_provenance_survives_compaction(self):
        evidence = [{
            "title": "Official release",
            "url": "https://example.org/release",
            "source": "example.org",
            "source_id": "S7",
            "published_date": "2026-12-01",
            "captured_at": "2026-12-28T10:00:00Z",
            "content": "Product 2.0 final release date: 2026-11-30.",
        }]
        result = compact_evidence_for_assessment("Product 2.0 final release date", evidence)[0]
        self.assertEqual(result["source_id"], "S7")
        self.assertEqual(result["published_date"], "2026-12-01")
        self.assertEqual(result["captured_at"], "2026-12-28T10:00:00Z")

    def test_same_domain_sources_share_independence_group(self):
        evidence = [
            {"title": "Page A", "url": "https://www.example.org/a", "source": "www.example.org", "content": "Project release date: 2026-10-01."},
            {"title": "Page B", "url": "https://example.org/b", "source": "example.org", "content": "Project stable release: 2026-10-01."},
            {"title": "Other publisher", "url": "https://other.test/a", "source": "other.test", "content": "Project release date: 2026-10-01."},
        ]
        result = compact_evidence_for_assessment("Project release date 2026", evidence)
        self.assertEqual(result[0]["independence_group"], "example.org")
        self.assertEqual(result[1]["independence_group"], "example.org")
        self.assertEqual(result[0]["same_domain_source_count"], 2)
        self.assertEqual(result[1]["same_domain_source_count"], 2)
        self.assertEqual(result[2]["same_domain_source_count"], 1)
        self.assertEqual(result[0]["source_id"], "S1")
        self.assertEqual(result[1]["source_id"], "S2")

    def test_oversized_passage_is_not_truncated_mid_fact(self):
        evidence = [{
            "title": "Long source",
            "url": "https://example.com",
            "source": "example.com",
            "content": "Python 3.14 release date: " + ("x" * 100),
        }]
        result = compact_evidence_for_assessment(
            "Python 3.14 release date", evidence, max_chars_per_source=30
        )
        self.assertEqual(result[0]["relevant_passages"], [])

    def test_provenance_is_retained_even_without_relevant_passages(self):
        evidence = [{
            "title": "Unrelated source",
            "url": "https://example.com",
            "source": "example.com",
            "content": "A document about an unrelated subject.",
        }]
        result = compact_evidence_for_assessment("Quantum computing claim", evidence)
        self.assertEqual(result[0]["title"], "Unrelated source")
        self.assertEqual(result[0]["url"], "https://example.com")
        self.assertEqual(result[0]["relevant_passages"], [])


    def test_python_314_false_release_date_keeps_event_date_context(self):
        evidence = [
            {
                "title": "Python Release Python 3.14.0",
                "url": "https://www.python.org/downloads/release/python-3140",
                "source": "www.python.org",
                "content": (
                    "# Python 3.14.0\n"
                    "This is the stable release of Python 3.14.0.\n"
                    "Release date: Oct. 7, 2025.\n"
                ),
            },
            {
                "title": "PEP 745 – Python 3.14 Release Schedule",
                "url": "https://peps.python.org/pep-0745",
                "source": "peps.python.org",
                "content": (
                    "# 3.14.0 schedule\n"
                    "- 3.14 development begins: Wednesday, 2024-05-08\n"
                    "- 3.14.0 alpha 1: Tuesday, 2024-10-15\n"
                    "- 3.14.0 final: Tuesday, 2025-10-07\n"
                ),
            },
        ]
        result = compact_evidence_for_assessment(
            "Python 3.14.0 was released on October 7, 2024.", evidence
        )
        official = result[0]["relevant_passages"]
        schedule = result[1]["relevant_passages"]

        self.assertTrue(any("Oct. 7, 2025" in p for p in official))
        self.assertTrue(any("3.14.0 final" in p and "2025-10-07" in p for p in schedule))
        self.assertTrue(any("alpha 1" in p and "2024-10-15" in p for p in schedule))
        self.assertTrue(any("development begins" in p and "2024-05-08" in p for p in schedule))
        self.assertFalse(any(p.endswith("Oct.") for p in official))


if __name__ == "__main__":
    unittest.main()
