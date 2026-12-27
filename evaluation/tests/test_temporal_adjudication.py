import unittest
from datetime import date
from evaluation.temporal_adjudication import parse_explicit_date, adjudicate_temporal_claim

class TemporalAdjudicationTests(unittest.TestCase):
    def fact(self, **overrides):
        base={"source_id":"S1","subject":"Python 3.14.0","event_type":"stable release",
              "predicate":"release date","value":"Oct. 7, 2025",
              "quote":"Release date: Oct. 7, 2025."}
        return {**base,**overrides}
    def test_parses_iso_and_month_name_dates(self):
        self.assertEqual(parse_explicit_date("2025-10-07"),date(2025,10,7))
        self.assertEqual(parse_explicit_date("October 7, 2025"),date(2025,10,7))
        self.assertEqual(parse_explicit_date("7 Oct 2025"),date(2025,10,7))
        self.assertEqual(parse_explicit_date("Sept. 7, 2025"),date(2025,9,7))
        self.assertEqual(parse_explicit_date("September 7th, 2025"),date(2025,9,7))
    def test_rejects_invalid_and_ambiguous_numeric_dates(self):
        self.assertIsNone(parse_explicit_date("07/10/2025"))
        self.assertIsNone(parse_explicit_date("February 30, 2025"))
    def test_same_event_date_supports_claim(self):
        r=adjudicate_temporal_claim("Python 3.14.0 was released on October 7, 2025.",[self.fact()])
        self.assertEqual(r["status"],"supported")
    def test_same_event_different_date_contradicts(self):
        r=adjudicate_temporal_claim("Python 3.14.0 was released on October 7, 2024.",[self.fact()])
        self.assertEqual(r["status"],"contradicted")
        self.assertEqual(r["evidence_date"],"2025-10-07")
    def test_alpha_fact_does_not_contradict_final_release_claim(self):
        alpha=self.fact(event_type="alpha release",value="October 15, 2024",
                        quote="3.14.0 alpha 1: Tuesday, 2024-10-15")
        r=adjudicate_temporal_claim("Python 3.14.0 was released on October 7, 2024.",[alpha])
        self.assertEqual(r["status"],"insufficient_evidence")
    def test_wrong_subject_abstains(self):
        r=adjudicate_temporal_claim("Python 3.14.0 was released on October 7, 2024.",
            [self.fact(subject="Python 3.13.0")])
        self.assertEqual(r["status"],"insufficient_evidence")
    def test_conflicting_dates_abstain(self):
        r=adjudicate_temporal_claim("Python 3.14.0 was released on October 7, 2024.",
            [self.fact(),self.fact(source_id="S2",value="October 8, 2025")])
        self.assertEqual(r["status"],"insufficient_evidence")
        self.assertEqual(r["reason"],"conflicting_matching_facts")
    def test_unparseable_claim_date_abstains(self):
        r=adjudicate_temporal_claim("Python 3.14.0 was released recently.",[self.fact()])
        self.assertEqual(r["reason"],"claim_date_unparsed")
    def test_release_candidate_fact_does_not_contradict_final_release_claim(self):
        candidate=self.fact(event_type="release candidate",value="September 1, 2025",
                            quote="Release candidate: September 1, 2025.")
        result=adjudicate_temporal_claim("Python 3.14.0 final release was October 7, 2025.",[candidate])
        self.assertEqual(result["status"],"insufficient_evidence")

    def test_alpha_and_beta_are_not_interchangeable(self):
        alpha=self.fact(event_type="alpha release",value="October 7, 2025")
        result=adjudicate_temporal_claim(
            "Python 3.14.0 beta release was October 7, 2025.",[alpha])
        self.assertEqual(result["status"],"insufficient_evidence")

    def test_maintenance_release_does_not_match_generic_release_claim(self):
        maintenance=self.fact(event_type="maintenance release",value="October 7, 2025")
        result=adjudicate_temporal_claim(
            "Python 3.14.0 was released on October 7, 2025.",[maintenance])
        self.assertEqual(result["status"],"insufficient_evidence")

    def test_security_release_does_not_match_generic_release_claim(self):
        security=self.fact(event_type="security release",value="October 7, 2025")
        result=adjudicate_temporal_claim(
            "Python 3.14.0 was released on October 7, 2025.",[security])
        self.assertEqual(result["status"],"insufficient_evidence")

    def test_matching_alpha_event_can_be_supported(self):
        alpha=self.fact(event_type="alpha release",value="October 7, 2025")
        result=adjudicate_temporal_claim(
            "Python 3.14.0 alpha release was October 7, 2025.",[alpha])
        self.assertEqual(result["status"],"supported")

    def test_fact_date_can_be_recovered_from_verbatim_quote(self):
        result=adjudicate_temporal_claim(
            "Python 3.14.0 was released on October 7, 2025.",
            [self.fact(value="date not normalized",quote="Final release: 2025-10-07")])
        self.assertEqual(result["status"],"supported")

    def test_non_list_facts_are_rejected(self):
        with self.assertRaisesRegex(ValueError,"facts must be a list"):
            adjudicate_temporal_claim("Python 3.14.0 was released on October 7, 2025.",None)

    def test_non_release_event_claim_abstains(self):
        r=adjudicate_temporal_claim("Python 3.14.0 development began on October 7, 2024.",[self.fact()])
        self.assertEqual(r["status"],"insufficient_evidence")

if __name__=="__main__": unittest.main()
