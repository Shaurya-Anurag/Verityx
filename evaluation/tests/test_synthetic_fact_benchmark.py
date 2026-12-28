import unittest

from evaluation.synthetic_fact_benchmark import build_synthetic_fact_dataset, validate_fact_dataset


class SyntheticFactBenchmarkTests(unittest.TestCase):
    def test_generation_is_deterministic_for_a_fixed_seed(self):
        self.assertEqual(build_synthetic_fact_dataset(count=20, seed=7),
                         build_synthetic_fact_dataset(count=20, seed=7))

    def test_generates_expected_count_and_splits(self):
        dataset = build_synthetic_fact_dataset(count=100, seed=20261228)
        self.assertEqual(len(dataset["cases"]), 100)
        counts = {split: sum(case["split"] == split for case in dataset["cases"])
                  for split in ("development", "validation", "test")}
        self.assertEqual(counts, {"development": 70, "validation": 20, "test": 10})

    def test_programmatic_reference_quotes_are_exact_source_substrings(self):
        dataset = build_synthetic_fact_dataset(count=25, seed=11)
        self.assertEqual(validate_fact_dataset(dataset), [])
        for case in dataset["cases"]:
            sources = {s["source_id"]: "\n".join(s["passages"]) for s in case["evidence_snapshot"]}
            for fact in case["annotation"]["gold_facts"]:
                self.assertIn(fact["quote"], sources[fact["source_id"]])

    def test_no_human_annotator_or_claim_label_is_fabricated(self):
        dataset = build_synthetic_fact_dataset(count=10, seed=3)
        self.assertEqual(dataset["reference_standard"], "programmatic_oracle")
        for case in dataset["cases"]:
            self.assertNotIn("gold_status", case)
            self.assertEqual(case["annotation"]["reference_type"], "programmatic_oracle")
            self.assertNotIn("annotator_count", case["annotation"])

    def test_different_seeds_change_generated_scenarios(self):
        self.assertNotEqual(build_synthetic_fact_dataset(count=20, seed=1),
                            build_synthetic_fact_dataset(count=20, seed=2))

    def test_rejects_too_small_dataset(self):
        with self.assertRaisesRegex(ValueError, "count"):
            build_synthetic_fact_dataset(count=9, seed=1)

    def test_rejects_invalid_reference_quote(self):
        dataset = build_synthetic_fact_dataset(count=10, seed=1)
        dataset["cases"][0]["annotation"]["gold_facts"][0]["quote"] = "not in source"
        self.assertTrue(any("verbatim source substring" in error
                            for error in validate_fact_dataset(dataset)))


if __name__ == "__main__":
    unittest.main()
