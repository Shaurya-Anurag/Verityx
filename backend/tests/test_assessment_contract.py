import unittest

from pydantic import ValidationError

from app.assessment_contract import validate_assessment_payload


class AssessmentPayloadContractTests(unittest.TestCase):
    def test_accepts_complete_valid_payload(self):
        result = validate_assessment_payload({
            "status": "current",
            "summary": "The evidence supports the claim.",
            "freshness_score": 82,
            "rationale": "Two current primary sources support it.",
        })
        self.assertEqual(result["status"], "current")
        self.assertEqual(result["freshness_score"], 82)

    def test_accepts_null_score_for_uncertain_assessment(self):
        result = validate_assessment_payload({
            "status": "insufficient_evidence",
            "summary": "The available sources do not establish the claim.",
            "freshness_score": None,
            "rationale": "No direct evidence was found.",
        })
        self.assertIsNone(result["freshness_score"])

    def test_rejects_boolean_score_instead_of_treating_it_as_integer(self):
        with self.assertRaises(ValidationError):
            validate_assessment_payload({
                "status": "current", "summary": "Supported.", "freshness_score": True,
                "rationale": "",
            })

    def test_rejects_numeric_string_score_instead_of_coercing(self):
        with self.assertRaises(ValidationError):
            validate_assessment_payload({
                "status": "current", "summary": "Supported.", "freshness_score": "82",
                "rationale": "",
            })

    def test_rejects_out_of_range_score_instead_of_clamping(self):
        with self.assertRaises(ValidationError):
            validate_assessment_payload({
                "status": "current", "summary": "Supported.", "freshness_score": 140,
                "rationale": "",
            })

    def test_rejects_unknown_status(self):
        with self.assertRaises(ValidationError):
            validate_assessment_payload({
                "status": "probably_true", "summary": "Maybe.", "freshness_score": 50,
                "rationale": "",
            })

    def test_rejects_blank_summary(self):
        with self.assertRaises(ValidationError):
            validate_assessment_payload({
                "status": "current", "summary": "  ", "freshness_score": 50,
                "rationale": "",
            })

    def test_rejects_unexpected_fields(self):
        with self.assertRaises(ValidationError):
            validate_assessment_payload({
                "status": "current", "summary": "Supported.", "freshness_score": 50,
                "rationale": "", "confidence_probability": 0.99,
            })

    def test_rejects_non_object_payload(self):
        with self.assertRaises(ValidationError):
            validate_assessment_payload(["current", "Supported.", 50])


if __name__ == "__main__":
    unittest.main()
