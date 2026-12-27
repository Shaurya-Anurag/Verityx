import unittest

from evaluation.evaluate_facts import evaluate_fact_run, score_fact_sets


class FactScoringTests(unittest.TestCase):
    def fact(self, **overrides):
        base = {
            "source_id": "S1", "subject": "Python 3.14.0",
            "event_type": "stable release", "predicate": "release date",
            "value": "Oct. 7, 2025", "quote": "Release date: Oct. 7, 2025.",
        }
        return {**base, **overrides}

    def test_exact_fact_match(self):
        result = score_fact_sets([self.fact()], [self.fact()])
        self.assertEqual((result["true_positive"], result["false_positive"], result["false_negative"]), (1, 0, 0))
        self.assertEqual(result["f1"], 1.0)

    def test_punctuation_and_case_are_normalized(self):
        predicted = self.fact(subject="PYTHON 3.14.0!", value="Oct 7 2025")
        result = score_fact_sets([self.fact()], [predicted])
        self.assertTrue(result["exact_set_match"])

    def test_wrong_event_type_is_not_a_match(self):
        result = score_fact_sets([self.fact()], [self.fact(event_type="alpha release")])
        self.assertEqual(result["true_positive"], 0)
        self.assertEqual(result["false_positive"], 1)
        self.assertEqual(result["false_negative"], 1)

    def test_wrong_source_is_not_a_match(self):
        result = score_fact_sets([self.fact()], [self.fact(source_id="S2")])
        self.assertEqual(result["f1"], 0.0)

    def test_empty_gold_and_prediction(self):
        result = score_fact_sets([], [])
        self.assertEqual(result["f1"], 1.0)

    def test_one_to_one_duplicate_handling(self):
        result = score_fact_sets([self.fact()], [self.fact(), self.fact()])
        self.assertEqual(result["true_positive"], 1)
        self.assertEqual(result["false_positive"], 1)

    def test_rejects_missing_fact_fields(self):
        with self.assertRaisesRegex(ValueError, "fact.value"):
            score_fact_sets([{"source_id": "S1"}], [])

    def test_run_keeps_provider_and_validation_failures_out_of_semantic_credit(self):
        dataset = {"dataset_id": "pilot", "cases": [
            {"id": "a", "annotation": {"gold_facts": [self.fact()]}},
            {"id": "b", "annotation": {"gold_facts": []}},
            {"id": "c", "annotation": {"gold_facts": []}},
        ]}
        predictions = {
            "a": {"execution_status": "completed", "validation_status": "passed", "extracted_facts": [self.fact()]},
            "b": {"execution_status": "provider_error", "validation_status": "not_run"},
            "c": {"execution_status": "completed", "validation_status": "failed"},
        }
        report = evaluate_fact_run(dataset, predictions)
        self.assertEqual(report["execution"]["provider_failures"], 1)
        self.assertEqual(report["execution"]["validation_failures"], 1)
        self.assertEqual(report["micro"]["true_positive"], 1)
        self.assertEqual(report["micro"]["false_negative"], 0)

    def test_prediction_id_mismatch_rejected(self):
        dataset = {"cases": [{"id": "a", "annotation": {"gold_facts": []}}]}
        with self.assertRaisesRegex(ValueError, "prediction ID mismatch"):
            evaluate_fact_run(dataset, {"b": {}})


if __name__ == "__main__":
    unittest.main()
