import unittest

from pydantic import ValidationError

from evaluation.fact_extraction import (
    FACT_EXTRACTION_PROMPT_VERSION,
    FACT_EXTRACTION_SYSTEM,
    validate_extracted_facts,
)


class FactExtractionValidationTests(unittest.TestCase):
    def setUp(self):
        self.sources = [
            {
                "source_id": "S1",
                "text": "Python 3.14.0 was released on October 7, 2025.",
            }
        ]
        self.valid_payload = {
            "facts": [
                {
                    "source_id": "S1",
                    "subject": "Python 3.14.0",
                    "event_type": "final release",
                    "predicate": "release date",
                    "value": "October 7, 2025",
                    "quote": "Python 3.14.0 was released on October 7, 2025.",
                }
            ]
        }

    def test_accepts_verbatim_source_grounded_fact(self):
        result = validate_extracted_facts(self.valid_payload, self.sources)
        self.assertEqual(len(result["facts"]), 1)
        self.assertEqual(result["facts"][0]["source_id"], "S1")

    def test_rejects_unknown_source_id(self):
        payload = {"facts": [{**self.valid_payload["facts"][0], "source_id": "S2"}]}
        with self.assertRaisesRegex(ValueError, "unknown source_id"):
            validate_extracted_facts(payload, self.sources)

    def test_rejects_non_verbatim_quote(self):
        payload = {
            "facts": [
                {
                    **self.valid_payload["facts"][0],
                    "quote": "Python 3.14.0 was released on October 7, 2024.",
                }
            ]
        }
        with self.assertRaisesRegex(ValueError, "exact substring"):
            validate_extracted_facts(payload, self.sources)


    def test_rejects_quote_attributed_to_wrong_source(self):
        sources = [
            {"source_id": "S1", "text": "Atlas was released on 2026-01-23."},
            {"source_id": "S2", "text": "Atlas security update was issued on 2025-04-14."},
        ]
        payload = {"facts": [{
            **self.valid_payload["facts"][0],
            "source_id": "S2",
            "quote": "Atlas was released on 2026-01-23.",
        }]}
        with self.assertRaisesRegex(ValueError, "exact substring"):
            validate_extracted_facts(payload, sources)

    def test_rejects_duplicate_source_ids(self):
        sources = self.sources + [dict(self.sources[0])]
        with self.assertRaisesRegex(ValueError, "duplicate source_id"):
            validate_extracted_facts(self.valid_payload, sources)

    def test_rejects_duplicate_facts(self):
        payload = {"facts": self.valid_payload["facts"] * 2}
        with self.assertRaisesRegex(ValueError, "duplicates an earlier fact"):
            validate_extracted_facts(payload, self.sources)

    def test_rejects_extra_model_fields(self):
        payload = {
            "facts": [
                {
                    **self.valid_payload["facts"][0],
                    "confidence": 0.99,
                }
            ]
        }
        with self.assertRaises(ValidationError):
            validate_extracted_facts(payload, self.sources)

    def test_allows_empty_extraction(self):
        self.assertEqual(
            validate_extracted_facts({"facts": []}, self.sources),
            {"facts": []},
        )


class FactExtractionPromptTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import json
        from pathlib import Path
        cls.case = json.loads(
            (Path(__file__).resolve().parents[1] / "datasets" / "temporal_pilot_v0.1.json")
            .read_text(encoding="utf-8")
        )["cases"][0]

    def test_source_builder_preserves_ids_and_exact_passages(self):
        from evaluation.fact_extraction import build_fact_extraction_sources
        sources = build_fact_extraction_sources(self.case)
        self.assertEqual([source["source_id"] for source in sources], ["S1", "S2"])
        self.assertIn("Release date: Oct. 7, 2025.", sources[0]["text"])
        self.assertIn("3.14.0 final: Tuesday, 2025-10-07", sources[1]["text"])

    def test_messages_exclude_gold_annotation_and_relation(self):
        import json
        from evaluation.fact_extraction import (
            build_fact_extraction_messages,
            build_fact_extraction_sources,
        )
        sources = build_fact_extraction_sources(self.case)
        messages = build_fact_extraction_messages(self.case["claim"], sources)
        serialized = json.dumps(messages)
        self.assertNotIn("gold_status", serialized)
        self.assertNotIn("annotation", serialized)
        self.assertNotIn("direct_support_for_corrected_date", serialized)
        self.assertNotIn("PEP 745 – Python 3.14 Release Schedule", serialized)

    def test_messages_include_claim_and_exact_source_text(self):
        import json
        from evaluation.fact_extraction import (
            build_fact_extraction_messages,
            build_fact_extraction_sources,
        )
        sources = build_fact_extraction_sources(self.case)
        messages = build_fact_extraction_messages(self.case["claim"], sources)
        payload = json.loads(messages[1]["content"])
        self.assertEqual(payload["claim"], self.case["claim"])
        self.assertEqual(payload["sources"][0]["source_id"], "S1")
        self.assertEqual(payload["sources"][0]["text"], sources[0]["text"])

    def test_prompt_declares_canonical_synthetic_predicates(self):
        self.assertEqual(FACT_EXTRACTION_PROMPT_VERSION, "source_fact_extraction_v3")
        self.assertIn('must use predicate "release date"', FACT_EXTRACTION_SYSTEM)
        self.assertIn('must use predicate "issue date"', FACT_EXTRACTION_SYSTEM)
        self.assertIn('Do not copy surface verb phrases', FACT_EXTRACTION_SYSTEM)
        self.assertIn('The canonical predicate must not alter the quote or value.', FACT_EXTRACTION_SYSTEM)


    def test_prompt_extracts_all_facts_for_claim_focal_entity_only(self):
        self.assertIn("single focal entity", FACT_EXTRACTION_SYSTEM)
        self.assertIn("all", FACT_EXTRACTION_SYSTEM)
        self.assertIn("Do not extract facts about other entities", FACT_EXTRACTION_SYSTEM)
        self.assertIn("including related event types and milestones", FACT_EXTRACTION_SYSTEM)

    def test_prompt_requires_source_local_quote_attribution(self):
        self.assertIn("Never copy a quote from one source and attribute it to another", FACT_EXTRACTION_SYSTEM)
        normalized_prompt = " ".join(FACT_EXTRACTION_SYSTEM.split())
        self.assertIn("exact contiguous substring", normalized_prompt)

    def test_prompt_keeps_event_type_distinct_from_predicate(self):
        self.assertIn("event_type identifies what happened", FACT_EXTRACTION_SYSTEM)
        self.assertIn("predicate identifies the attribute", FACT_EXTRACTION_SYSTEM)


    def test_identifies_focal_entity_from_claim_and_evidence(self):
        from evaluation.fact_extraction import identify_focal_entity
        sources = [
            {"source_id": "S1", "text": "The stable release of Project Atlas-0001 was published on 2026-01-23.\nThe stable release of Project Borealis-0001 was published on 2027-10-27."}
        ]
        self.assertEqual(
            identify_focal_entity("What was the stable release date for Project Atlas-0001?", sources),
            "Project Atlas-0001",
        )

    def test_filters_distractor_entity_passages_without_changing_source_id(self):
        from evaluation.fact_extraction import filter_sources_to_focal_entity
        sources = [{
            "source_id": "S1",
            "text": "Atlas fact.\nBorealis distractor.\nAnother Atlas fact.",
        }]
        filtered = filter_sources_to_focal_entity(sources, "Atlas")
        self.assertEqual(filtered, [{
            "source_id": "S1",
            "text": "Atlas fact.\nAnother Atlas fact.",
        }])

    def test_focal_entity_detection_fails_closed_when_ambiguous(self):
        from evaluation.fact_extraction import identify_focal_entity
        sources = [{"source_id": "S1", "text": "Project Atlas-0001 and Project Borealis-0001."}]
        with self.assertRaisesRegex(ValueError, "ambiguous focal entity"):
            identify_focal_entity(
                "Compare Project Atlas-0001 with Project Borealis-0001", sources
            )

    def test_duplicate_source_ids_are_rejected(self):
        from evaluation.fact_extraction import build_fact_extraction_sources
        case = dict(self.case)
        case["evidence_snapshot"] = [
            dict(self.case["evidence_snapshot"][0]),
            {**self.case["evidence_snapshot"][1], "source_id": "S1"},
        ]
        with self.assertRaisesRegex(ValueError, "duplicate source_id"):
            build_fact_extraction_sources(case)


class ControlledFactLabelNormalizationTests(unittest.TestCase):
    def test_expands_truncated_release_event_type_from_exact_quote(self):
        from evaluation.fact_extraction import canonicalize_controlled_fact_labels
        facts = [{
            "event_type": "stable",
            "predicate": "release date",
            "quote": "The stable release of Project Atlas was published on 2026-01-23.",
        }]
        result = canonicalize_controlled_fact_labels(facts)
        self.assertEqual(result[0]["event_type"], "stable release")
        self.assertEqual(result[0]["predicate"], "release date")

    def test_normalizes_surface_release_predicate_from_exact_quote(self):
        from evaluation.fact_extraction import canonicalize_controlled_fact_labels
        facts = [{
            "event_type": "alpha release",
            "predicate": "publish date",
            "quote": "The alpha release of Project Atlas was published on 2026-01-23.",
        }]
        result = canonicalize_controlled_fact_labels(facts)
        self.assertEqual(result[0]["event_type"], "alpha release")
        self.assertEqual(result[0]["predicate"], "release date")

    def test_normalizes_security_update_only_when_quote_supports_it(self):
        from evaluation.fact_extraction import canonicalize_controlled_fact_labels
        facts = [{
            "event_type": "security update",
            "predicate": "issue date",
            "quote": "The security update for Project Atlas was issued on 2025-04-14.",
        }]
        result = canonicalize_controlled_fact_labels(facts)
        self.assertEqual(result[0]["event_type"], "security update")
        self.assertEqual(result[0]["predicate"], "issue date")

    def test_does_not_rewrite_unrecognized_quote(self):
        from evaluation.fact_extraction import canonicalize_controlled_fact_labels
        facts = [{
            "event_type": "deployment",
            "predicate": "publish date",
            "quote": "Project Atlas entered production in January.",
        }]
        result = canonicalize_controlled_fact_labels(facts)
        self.assertEqual(result, facts)

    def test_does_not_mutate_input_facts(self):
        from evaluation.fact_extraction import canonicalize_controlled_fact_labels
        facts = [{
            "event_type": "beta",
            "predicate": "publish date",
            "quote": "The beta release of Project Atlas was published on 2026-01-23.",
        }]
        canonicalize_controlled_fact_labels(facts)
        self.assertEqual(facts[0]["event_type"], "beta")


class FocalEntitySubjectCanonicalizationTests(unittest.TestCase):
    def test_canonicalizes_event_subject_when_quote_proves_entity(self):
        from evaluation.fact_extraction import canonicalize_focal_entity_subjects
        focal = "Project Atlas-0014"
        facts = [{"subject": "maintenance release of Project Atlas-0014", "quote": "The maintenance release of Project Atlas-0014 was published on 2025-11-28."}]
        self.assertEqual(canonicalize_focal_entity_subjects(facts, focal)[0]["subject"], focal)
        self.assertEqual(facts[0]["subject"], "maintenance release of Project Atlas-0014")

    def test_canonicalizes_bare_event_subject_when_quote_proves_entity(self):
        from evaluation.fact_extraction import canonicalize_focal_entity_subjects
        facts = [{"subject": "alpha release", "quote": "The alpha release of Project Atlas-0082 was published on 2025-12-29."}]
        self.assertEqual(canonicalize_focal_entity_subjects(facts, "Project Atlas-0082")[0]["subject"], "Project Atlas-0082")

    def test_rejects_unrelated_subject_prefix(self):
        from evaluation.fact_extraction import canonicalize_focal_entity_subjects
        facts = [{"subject": "Project Borealis controls Project Atlas-0014", "quote": "The maintenance release of Project Atlas-0014 was published on 2025-11-28."}]
        with self.assertRaisesRegex(ValueError, "not a recognized controlled event subject"):
            canonicalize_focal_entity_subjects(facts, "Project Atlas-0014")

    def test_rejects_quote_without_focal_entity(self):
        from evaluation.fact_extraction import canonicalize_focal_entity_subjects
        facts = [{"subject": "maintenance release of Project Atlas-0014", "quote": "The maintenance release was published on 2025-11-28."}]
        with self.assertRaisesRegex(ValueError, "does not establish a local controlled-event association"):
            canonicalize_focal_entity_subjects(facts, "Project Atlas-0014")


class AdversarialFocalSubjectPolicyTests(unittest.TestCase):
    def test_hand_authored_adversarial_cases_match_policy_expectations(self):
        import json
        from pathlib import Path
        from evaluation.fact_extraction import canonicalize_focal_entity_subjects

        cases_path = Path(__file__).resolve().parents[1] / "adversarial_subject_cases.json"
        cases = json.loads(cases_path.read_text(encoding="utf-8"))
        mismatches = []
        for case in cases:
            fact = {"subject": case["subject"], "quote": case["quote"]}
            try:
                canonicalize_focal_entity_subjects([fact], case["focal"])
                observed = "accept"
            except ValueError:
                observed = "reject"
            if observed != case["expected"]:
                mismatches.append((case["id"], case["expected"], observed))
        self.assertEqual(mismatches, [])

    def test_rejects_focal_entity_in_separate_sentence(self):
        from evaluation.fact_extraction import canonicalize_focal_entity_subjects
        fact = {
            "subject": "maintenance release",
            "quote": "Project Atlas was discussed. The maintenance release of Project Borealis was published.",
        }
        with self.assertRaisesRegex(ValueError, "local controlled-event association"):
            canonicalize_focal_entity_subjects([fact], "Project Atlas")

    def test_accepts_joint_entity_association(self):
        from evaluation.fact_extraction import canonicalize_focal_entity_subjects
        fact = {
            "subject": "stable release",
            "quote": "The stable release of Project Atlas and Project Borealis was published.",
        }
        result = canonicalize_focal_entity_subjects([fact], "Project Atlas")
        self.assertEqual(result[0]["subject"], "Project Atlas")

    def test_does_not_mutate_input_facts(self):
        from evaluation.fact_extraction import canonicalize_focal_entity_subjects
        fact = {
            "subject": "maintenance release",
            "quote": "The maintenance release of Project Atlas was published on 2025-11-28.",
        }
        canonicalize_focal_entity_subjects([fact], "Project Atlas")
        self.assertEqual(fact["subject"], "maintenance release")


if __name__ == "__main__":
    unittest.main()
