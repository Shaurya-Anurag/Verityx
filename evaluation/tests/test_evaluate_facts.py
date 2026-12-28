import unittest
from evaluation.evaluate_facts import evaluate_fact_run, score_fact_sets, bootstrap_fact_confidence_intervals

class FactScoringTests(unittest.TestCase):
    def fact(self, **overrides):
        base={"source_id":"S1","subject":"Python 3.14.0","event_type":"stable release",
              "predicate":"release date","value":"Oct. 7, 2025","quote":"Release date: Oct. 7, 2025."}
        return {**base,**overrides}
    def test_exact_fact_match(self):
        r=score_fact_sets([self.fact()],[self.fact()])
        self.assertEqual((r["true_positive"],r["false_positive"],r["false_negative"]),(1,0,0))
        self.assertEqual(r["f1"],1.0)
    def test_punctuation_and_case_normalized(self):
        self.assertTrue(score_fact_sets([self.fact()],[self.fact(subject="PYTHON 3.14.0!",value="Oct 7 2025")])["exact_set_match"])
    def test_wrong_event_type_not_match(self):
        r=score_fact_sets([self.fact()],[self.fact(event_type="alpha release")])
        self.assertEqual((r["true_positive"],r["false_positive"],r["false_negative"]),(0,1,1))
    def test_wrong_source_not_match(self):
        self.assertEqual(score_fact_sets([self.fact()],[self.fact(source_id="S2")])["f1"],0.0)
    def test_empty_sets(self):
        self.assertEqual(score_fact_sets([],[])["f1"],1.0)
    def test_duplicate_one_to_one(self):
        r=score_fact_sets([self.fact()],[self.fact(),self.fact()])
        self.assertEqual((r["true_positive"],r["false_positive"]),(1,1))
    def test_missing_field_rejected(self):
        incomplete = self.fact()
        del incomplete["value"]
        with self.assertRaisesRegex(ValueError,"fact.value"):
            score_fact_sets([incomplete],[])
    def test_failures_excluded_from_semantic_metrics(self):
        d={"dataset_id":"pilot","cases":[
            {"id":"a","annotation":{"gold_facts":[self.fact()]}},
            {"id":"b","annotation":{"gold_facts":[self.fact()]}},
            {"id":"c","annotation":{"gold_facts":[self.fact()]}}]}
        p={"a":{"execution_status":"completed","validation_status":"passed","extracted_facts":[self.fact()]},
           "b":{"execution_status":"provider_error","validation_status":"not_run"},
           "c":{"execution_status":"completed","validation_status":"failed"}}
        r=evaluate_fact_run(d,p)
        self.assertEqual(r["execution"]["unscored"],2)
        self.assertEqual(r["micro"]["true_positive"],1)
        self.assertEqual(r["micro"]["false_negative"],0)
        self.assertEqual(r["micro"]["gold_facts"],1)
    def test_prediction_id_mismatch(self):
        d={"cases":[{"id":"a","annotation":{"gold_facts":[]}}]}
        with self.assertRaisesRegex(ValueError,"prediction ID mismatch"): evaluate_fact_run(d,{"b":{}})

    def test_macro_metrics_average_cases_without_pooling_fact_counts(self):
        d={"dataset_id":"pilot","cases":[
            {"id":"a","annotation":{"gold_facts":[self.fact()]}},
            {"id":"b","annotation":{"gold_facts":[self.fact(),self.fact(value="Oct. 8, 2025")]}}]}
        p={
            "a":{"execution_status":"completed","validation_status":"passed","extracted_facts":[self.fact()]},
            "b":{"execution_status":"completed","validation_status":"passed","extracted_facts":[self.fact()]},
        }
        result=evaluate_fact_run(d,p)
        self.assertAlmostEqual(result["macro"]["precision"], 1.0)
        self.assertAlmostEqual(result["macro"]["recall"], 0.75)
        self.assertAlmostEqual(result["macro"]["f1"], 0.8333333333)
        self.assertEqual(result["macro"]["scored_cases"], 2)

    def test_macro_is_null_when_every_case_is_unscored(self):
        d={"cases":[{"id":"a","annotation":{"gold_facts":[self.fact()]}}]}
        p={"a":{"execution_status":"provider_error","validation_status":"not_run"}}
        result=evaluate_fact_run(d,p)
        self.assertIsNone(result["macro"]["f1"])
        self.assertEqual(result["macro"]["scored_cases"], 0)


    def test_case_bootstrap_is_reproducible_and_reports_sample_size(self):
        dataset = {"dataset_id": "pilot", "cases": [
            {"id": "a", "annotation": {"gold_facts": [self.fact()]}},
            {"id": "b", "annotation": {"gold_facts": [self.fact()]}},
        ]}
        predictions = {
            "a": {"execution_status": "completed", "validation_status": "passed", "extracted_facts": [self.fact()]},
            "b": {"execution_status": "completed", "validation_status": "passed", "extracted_facts": []},
        }
        report = evaluate_fact_run(dataset, predictions)
        first = bootstrap_fact_confidence_intervals(report, n_bootstrap=200, seed=9)
        second = bootstrap_fact_confidence_intervals(report, n_bootstrap=200, seed=9)
        self.assertEqual(first, second)
        self.assertEqual(first["scored_cases"], 2)
        self.assertIn("micro_f1", first)
        self.assertIn("macro_f1", first)

    def test_bootstrap_returns_none_when_no_cases_are_scored(self):
        report = {"case_reports": [{"id": "x", "scored": False}]}
        self.assertIsNone(bootstrap_fact_confidence_intervals(report, n_bootstrap=100))


if __name__=="__main__": unittest.main()
