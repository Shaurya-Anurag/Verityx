import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock

import httpx

from evaluation.run_fact_extraction import extract_case, run_dataset, build_run_metadata
from evaluation.fact_extraction import FACT_EXTRACTION_PROMPT_VERSION


class FactExtractionRunnerTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.dataset = json.loads(
            (Path(__file__).resolve().parents[1] / "datasets" / "temporal_pilot_v0.1.json")
            .read_text(encoding="utf-8")
        )
        cls.case = cls.dataset["cases"][0]

    def mock_client(self, content, **body_overrides):
        body = {
            "model": "qwen3:4b",
            "message": {"role": "assistant", "content": content},
            "done": True,
            "done_reason": "stop",
            "prompt_eval_count": 372,
            "eval_count": 179,
            "eval_duration": 29_060_000_000,
            "total_duration": 42_890_000_000,
            **body_overrides,
        }
        response = Mock()
        response.json.return_value = body
        response.raise_for_status.return_value = None
        client = Mock()
        client.post.return_value = response
        return client

    def valid_content(self):
        return json.dumps({"facts": [{
            "source_id": "S1",
            "subject": "Python 3.14.0",
            "event_type": "stable release",
            "predicate": "release date",
            "value": "Oct. 7, 2025",
            "quote": "Release date: Oct. 7, 2025.",
        }]})

    def test_run_metadata_binds_dataset_model_and_prompt_provenance(self):
        metadata = build_run_metadata(
            self.dataset, endpoint="http://localhost:11434/api/chat",
            model="qwen3:4b", timeout_seconds=300, temperature=0.1, max_tokens=700,
        )
        self.assertEqual(metadata["schema_version"], "verityx_fact_extraction_run_v1")
        self.assertEqual(metadata["dataset"]["case_count"], len(self.dataset["cases"]))
        self.assertEqual(len(metadata["dataset"]["sha256"]), 64)
        self.assertEqual(metadata["model"]["name"], "qwen3:4b")
        self.assertEqual(metadata["prompt"]["version"], FACT_EXTRACTION_PROMPT_VERSION)
        self.assertEqual(len(metadata["prompt"]["sha256"]), 64)

    def test_success_records_raw_and_validated_facts_and_metrics(self):
        # Keep the quoted date in the same passage supplied to the model.
        # The runner must not accept quotes from passages removed by focal-entity
        # filtering, even when those passages belong to the same source.
        case = {
            **self.case,
            "evidence_snapshot": [{
                **self.case["evidence_snapshot"][0],
                "passages": [
                    "Python 3.14.0 stable release. Release date: Oct. 7, 2025."
                ],
            }],
        }
        client = self.mock_client(self.valid_content())
        row = extract_case(
            client, case, endpoint="http://localhost:11434/api/chat",
            model="qwen3:4b", timeout_seconds=300, temperature=0.1, max_tokens=700,
        )
        self.assertEqual(row["execution_status"], "completed")
        self.assertEqual(row["validation_status"], "passed")
        self.assertEqual(row["raw_response"], self.valid_content())
        self.assertEqual(len(row["extracted_facts"]), 1)
        self.assertEqual(row["ollama"]["prompt_eval_count"], 372)
        self.assertGreaterEqual(row["latency_seconds"], 0)


    def test_runner_sends_only_focal_entity_passages_to_model(self):
        case = {
            "id": "scope-test",
            "claim": "What was the release date for Project Atlas-0001?",
            "evidence_snapshot": [{
                "source_id": "S1",
                "title": "record",
                "url": "https://example.test",
                "domain": "example.test",
                "passages": [
                    "Project Atlas-0001 was released on 2026-01-23.",
                    "Project Borealis-0001 was released on 2027-10-27.",
                ],
            }],
        }
        payload = {"facts": [{
            "source_id": "S1",
            "subject": "Project Atlas-0001",
            "event_type": "release",
            "predicate": "release date",
            "value": "2026-01-23",
            "quote": "Project Atlas-0001 was released on 2026-01-23.",
        }]}
        client = self.mock_client(json.dumps(payload))
        row = extract_case(
            client, case, endpoint="http://localhost:11434/api/chat",
            model="qwen3:4b", timeout_seconds=300, temperature=0.1, max_tokens=700,
        )
        sent = json.loads(client.post.call_args.kwargs["json"]["messages"][1]["content"])
        self.assertEqual(row["focal_entity"], "Project Atlas-0001")
        self.assertEqual(row["source_count"], 1)
        self.assertEqual(row["filtered_source_count"], 1)
        self.assertNotIn("Borealis", sent["sources"][0]["text"])
        self.assertEqual(row["validation_status"], "passed")

    def test_runner_rejects_quote_from_filtered_out_distractor_passage(self):
        case = {
            "id": "scope-quote-test",
            "claim": "What was the release date for Project Atlas-0001?",
            "evidence_snapshot": [{
                "source_id": "S1",
                "title": "record",
                "url": "https://example.test",
                "domain": "example.test",
                "passages": [
                    "Project Atlas-0001 was released on 2026-01-23.",
                    "Project Borealis-0001 was released on 2027-10-27.",
                ],
            }],
        }
        # The model is given only the Atlas passage, but attempts to cite the
        # excluded Borealis passage while labelling the fact as Atlas.
        payload = {"facts": [{
            "source_id": "S1",
            "subject": "Project Atlas-0001",
            "event_type": "release",
            "predicate": "release date",
            "value": "2027-10-27",
            "quote": "Project Borealis-0001 was released on 2027-10-27.",
        }]}
        row = extract_case(
            self.mock_client(json.dumps(payload)), case,
            endpoint="http://localhost:11434/api/chat", model="qwen3:4b",
            timeout_seconds=300, temperature=0.1, max_tokens=700,
        )
        self.assertEqual(row["execution_status"], "completed")
        self.assertEqual(row["validation_status"], "failed")
        self.assertEqual(row["error_type"], "validation_error")
        self.assertIn("exact substring", row["error"])

    def test_runner_rejects_fact_subject_outside_focal_entity(self):
        case = {
            "id": "scope-test",
            "claim": "What was the release date for Project Atlas-0001?",
            "evidence_snapshot": [{
                "source_id": "S1",
                "title": "record",
                "url": "https://example.test",
                "domain": "example.test",
                "passages": ["Project Atlas-0001 was released on 2026-01-23."],
            }],
        }
        payload = {"facts": [{
            "source_id": "S1",
            "subject": "Project Borealis-0001",
            "event_type": "release",
            "predicate": "release date",
            "value": "2026-01-23",
            "quote": "Project Atlas-0001 was released on 2026-01-23.",
        }]}
        row = extract_case(
            self.mock_client(json.dumps(payload)), case,
            endpoint="http://localhost:11434/api/chat", model="qwen3:4b",
            timeout_seconds=300, temperature=0.1, max_tokens=700,
        )
        self.assertEqual(row["validation_status"], "failed")
        self.assertRegex(row["error"], "does not prove|not a recognized controlled event subject")

    def test_non_verbatim_quote_is_validation_failure_not_provider_failure(self):
        payload = json.loads(self.valid_content())
        payload["facts"][0]["quote"] = "The release happened in 2024."
        row = extract_case(
            self.mock_client(json.dumps(payload)), self.case,
            endpoint="http://localhost:11434/api/chat", model="qwen3:4b",
            timeout_seconds=300, temperature=0.1, max_tokens=700,
        )
        self.assertEqual(row["execution_status"], "completed")
        self.assertEqual(row["validation_status"], "failed")
        self.assertEqual(row["error_type"], "validation_error")
        self.assertIsNone(row["extracted_facts"])
        self.assertIsNotNone(row["raw_response"])

    def test_malformed_json_is_invalid_response(self):
        row = extract_case(
            self.mock_client("{not-json"), self.case,
            endpoint="http://localhost:11434/api/chat", model="qwen3:4b",
            timeout_seconds=300, temperature=0.1, max_tokens=700,
        )
        self.assertEqual(row["error_type"], "invalid_response")
        self.assertEqual(row["validation_status"], "failed")

    def test_provider_failure_is_separate(self):
        client = Mock()
        client.post.side_effect = httpx.ConnectError("offline")
        row = extract_case(
            client, self.case, endpoint="http://localhost:11434/api/chat",
            model="qwen3:4b", timeout_seconds=300, temperature=0.1, max_tokens=700,
        )
        self.assertEqual(row["execution_status"], "provider_error")
        self.assertEqual(row["validation_status"], "not_run")
        self.assertEqual(row["error_type"], "provider_error")

    def test_truncated_generation_is_invalid_response(self):
        row = extract_case(
            self.mock_client(self.valid_content(), done_reason="length"), self.case,
            endpoint="http://localhost:11434/api/chat", model="qwen3:4b",
            timeout_seconds=300, temperature=0.1, max_tokens=700,
        )
        self.assertEqual(row["error_type"], "invalid_response")
        self.assertIn("truncated", row["error"])

    def test_runner_refuses_to_overwrite_existing_output(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "run.jsonl"
            output.write_text("keep me", encoding="utf-8")
            with self.assertRaises(FileExistsError):
                run_dataset(
                    self.dataset, output, endpoint="http://localhost:11434/api/chat",
                    model="qwen3:4b",
                )
            self.assertEqual(output.read_text(encoding="utf-8"), "keep me")


    def test_runner_canonicalizes_quote_grounded_event_subject(self):
        case = {"id":"subject-normalization-test","claim":"What was the maintenance release date for Project Atlas-0014?","evidence_snapshot":[{"source_id":"S1","title":"record","url":"https://example.test","domain":"example.test","passages":["The maintenance release of Project Atlas-0014 was published on 2025-11-28."]}]}
        payload = {"facts":[{"source_id":"S1","subject":"maintenance release of Project Atlas-0014","event_type":"maintenance","predicate":"release date","value":"2025-11-28","quote":"The maintenance release of Project Atlas-0014 was published on 2025-11-28."}]}
        row = extract_case(self.mock_client(json.dumps(payload)),case,endpoint="http://localhost:11434/api/chat",model="qwen3:1.7b",timeout_seconds=300,temperature=0.1,max_tokens=700)
        self.assertEqual(row["validation_status"],"passed")
        self.assertEqual(row["extracted_facts"][0]["subject"],"Project Atlas-0014")


if __name__ == "__main__":
    unittest.main()
