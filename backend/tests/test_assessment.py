import json
import os
import unittest
from unittest.mock import patch

import httpx

from app.main import assess
from app.evidence import compact_evidence_for_assessment


VALID = {
    "status": "current",
    "summary": "The supplied evidence supports the claim.",
    "freshness_score": 82,
    "rationale": "The sources directly support the claim.",
}


class _FakeResponse:
    def __init__(self, payload):
        self.payload = payload

    def raise_for_status(self):
        return None

    def json(self):
        return self.payload


class _FakeAsyncClient:
    payload = {"choices": [{"message": {"content": json.dumps(VALID)}}]}
    timeout_seen = None
    request_seen = None

    def __init__(self, *args, **kwargs):
        type(self).timeout_seen = kwargs.get("timeout")

    async def __aenter__(self):
        return self

    async def __aexit__(self, *args):
        return False

    async def post(self, url, headers=None, json=None):
        type(self).request_seen = json
        return _FakeResponse(type(self).payload)


class _TimeoutAsyncClient(_FakeAsyncClient):
    async def post(self, url, headers=None, json=None):
        raise httpx.ReadTimeout("simulated gateway read timeout")


class EvidenceCompactionTests(unittest.TestCase):
    def test_compaction_preserves_claim_relevant_release_milestones(self):
        evidence = [
            {
                "title": "Official release",
                "url": "https://www.python.org/downloads/release/python-3140",
                "source": "www.python.org",
                "score": 0.9,
                "content": (
                    "Python 3.14.0 stable release. Release date: Oct. 7, 2025. "
                    "Unrelated note: Python 3.16 planned for 2027."
                ),
            }
        ]
        compact = compact_evidence_for_assessment(
            "Python 3.14.0 was released on October 7, 2024.", evidence
        )
        self.assertEqual(len(compact), 1)
        self.assertEqual(compact[0]["url"], evidence[0]["url"])
        passages = " ".join(compact[0]["relevant_passages"])
        self.assertIn("2025", passages)
        self.assertTrue(compact[0]["relevant_passages"])

    def test_compaction_keeps_source_identity_when_no_passage_matches(self):
        evidence = [{
            "title": "Unrelated source",
            "url": "https://example.com",
            "source": "example.com",
            "content": "A document about an unrelated subject.",
        }]
        compact = compact_evidence_for_assessment("Quantum computing claim", evidence)
        self.assertEqual(compact[0]["title"], "Unrelated source")
        self.assertEqual(compact[0]["url"], "https://example.com")
        self.assertEqual(compact[0]["relevant_passages"], [])

class AssessmentContractTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        _FakeAsyncClient.payload = {"choices": [{"message": {"content": json.dumps(VALID)}}]}
        _FakeAsyncClient.timeout_seen = None
        _FakeAsyncClient.request_seen = None

    def bifrost_env(self):
        return {
            "BIFROST_BASE_URL": "http://bifrost.test/v1",
            "BIFROST_MODEL": "test-model",
            "BIFROST_API_KEY": "test-key",
        }

    async def test_without_bifrost_returns_retrieval_only_not_a_verdict(self):
        env = {
            "TAVILY_API_KEY": "test",
            "BIFROST_BASE_URL": "",
            "BIFROST_MODEL": "",
            "BIFROST_API_KEY": "",
        }
        with patch.dict(os.environ, env, clear=True):
            result = await assess("A sufficiently long claim for testing.", [{"title": "Source"}], None)

        self.assertEqual(result["status"], "insufficient_evidence")
        self.assertEqual(result["method"], "retrieval_only")
        self.assertIsNone(result["freshness_score"])

    async def test_empty_evidence_remains_insufficient(self):
        with patch.dict(os.environ, {}, clear=True):
            result = await assess("A sufficiently long claim for testing.", [], None)

        self.assertEqual(result["status"], "insufficient_evidence")
        self.assertIsNone(result["freshness_score"])

    async def test_bifrost_response_obeys_assessment_contract(self):
        with patch.dict(os.environ, self.bifrost_env(), clear=True), patch("app.main.httpx.AsyncClient", _FakeAsyncClient):
            result = await assess(
                "A sufficiently long claim for testing.",
                [{"title": "Official source", "content": "Supporting evidence"}],
                "Search summary",
            )

        self.assertEqual(result["status"], "current")
        self.assertEqual(result["method"], "bifrost")
        self.assertEqual(result["freshness_score"], 82)
        self.assertTrue(result["rationale"])
        self.assertEqual(result["execution_status"], "completed")
        self.assertEqual(result["audit"]["provider"], "bifrost_openai_compatible")
        self.assertEqual(result["audit"]["model"], "test-model")
        self.assertEqual(len(result["audit"]["raw_response_sha256"]), 64)
        self.assertEqual(result["audit"]["raw_response"], json.dumps(VALID))
        self.assertEqual(_FakeAsyncClient.request_seen["max_tokens"], 700)
        self.assertEqual(_FakeAsyncClient.timeout_seen.read, 240)
        request = _FakeAsyncClient.request_seen
        self.assertEqual(request["response_format"]["type"], "json_schema")
        self.assertTrue(request["response_format"]["json_schema"]["strict"])
        self.assertIn("evidence_sources", json.loads(request["messages"][1]["content"]))
        self.assertIn("CONTRADICTS", request["messages"][0]["content"])
        self.assertNotIn("search_answer", json.loads(request["messages"][1]["content"]))

    async def test_timeout_is_provider_failure_not_semantic_abstention(self):
        with patch.dict(os.environ, self.bifrost_env(), clear=True), patch("app.main.httpx.AsyncClient", _TimeoutAsyncClient):
            result = await assess("A sufficiently long claim for testing.", [{"title": "Source"}], None)

        self.assertEqual(result["status"], "insufficient_evidence")
        self.assertEqual(result["method"], "provider_error")
        self.assertEqual(result["execution_status"], "provider_error")
        self.assertEqual(result["audit"]["failure_type"], "ReadTimeout")
        self.assertIn("timed out", result["rationale"])

    async def test_malformed_json_is_provider_failure(self):
        _FakeAsyncClient.payload = {"choices": [{"message": {"content": '{"status":"current","summary":"unfinished'}}]}
        with patch.dict(os.environ, self.bifrost_env(), clear=True), patch("app.main.httpx.AsyncClient", _FakeAsyncClient):
            result = await assess("A sufficiently long claim for testing.", [{"title": "Source"}], None)

        self.assertEqual(result["status"], "insufficient_evidence")
        self.assertIn("malformed or incomplete JSON", result["rationale"])

    async def test_truncated_generation_is_detected_before_json_parsing(self):
        _FakeAsyncClient.payload = {
            "choices": [{"finish_reason": "length", "message": {"content": '{"status":"current"'}}]
        }
        with patch.dict(os.environ, self.bifrost_env(), clear=True), patch("app.main.httpx.AsyncClient", _FakeAsyncClient):
            result = await assess("A sufficiently long claim for testing.", [{"title": "Source"}], None)

        self.assertEqual(result["status"], "insufficient_evidence")
        self.assertEqual(result["execution_status"], "provider_error")
        self.assertIn("output-token limit", result["rationale"])

    async def test_empty_model_content_is_rejected(self):
        _FakeAsyncClient.payload = {"choices": [{"message": {"content": ""}}]}
        with patch.dict(os.environ, self.bifrost_env(), clear=True), patch("app.main.httpx.AsyncClient", _FakeAsyncClient):
            result = await assess("A sufficiently long claim for testing.", [{"title": "Source"}], None)

        self.assertEqual(result["status"], "insufficient_evidence")
        self.assertEqual(result["execution_status"], "provider_error")
        self.assertIn("empty or non-text", result["rationale"])


if __name__ == "__main__":
    unittest.main()
