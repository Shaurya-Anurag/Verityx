import unittest

from pydantic import ValidationError

from evaluation.fact_extraction import validate_extracted_facts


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


if __name__ == "__main__":
    unittest.main()
