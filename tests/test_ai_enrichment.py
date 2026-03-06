"""Tests for the AI enrichment module."""
import sys
import json
import time
import pytest
from pathlib import Path
from unittest.mock import patch, MagicMock
import threading

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "ai-enrichment"))

from enrich_with_claude import (
    ClaudeEnricher,
    EnrichmentConfig,
    EnrichmentResult,
    RateLimitHandler,
)


class TestRateLimitHandler:
    """Tests for the RateLimitHandler class."""

    def test_initial_state_no_wait(self):
        """Should not require waiting initially."""
        handler = RateLimitHandler()
        assert handler.should_wait() == 0

    def test_set_retry_after_causes_wait(self):
        """After setting retry-after, should_wait returns positive value."""
        handler = RateLimitHandler()
        handler.set_retry_after(10.0)
        wait = handler.should_wait()
        assert wait > 0
        assert wait <= 10.0

    def test_wait_expires(self):
        """Wait should expire after the specified duration."""
        handler = RateLimitHandler()
        handler.set_retry_after(0.05)  # 50ms
        time.sleep(0.1)
        assert handler.should_wait() == 0

    def test_thread_safety(self):
        """Multiple threads should be able to use the handler safely."""
        handler = RateLimitHandler()
        results = []

        def worker():
            handler.set_retry_after(0.01)
            results.append(handler.should_wait())

        threads = [threading.Thread(target=worker) for _ in range(10)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()

        assert len(results) == 10


class TestEnrichmentConfig:
    """Tests for the EnrichmentConfig dataclass."""

    def test_defaults(self):
        config = EnrichmentConfig(
            endpoint="https://api.test.com",
            deployment="test-model",
            api_key="test-key"
        )
        assert config.max_workers == 25
        assert config.max_retries == 5
        assert config.timeout == 120

    def test_custom_values(self):
        config = EnrichmentConfig(
            endpoint="https://api.test.com",
            deployment="test-model",
            api_key="test-key",
            max_workers=10,
            max_retries=3,
            timeout=60
        )
        assert config.max_workers == 10
        assert config.max_retries == 3


class TestEnrichmentResult:
    """Tests for the EnrichmentResult dataclass."""

    def test_all_fields_default_to_none(self):
        result = EnrichmentResult(interaction_id="test-1")
        assert result.summary is None
        assert result.intent is None
        assert result.sentiment is None
        assert result.products is None
        assert result.error is None


class TestClaudeEnricher:
    """Tests for the ClaudeEnricher class."""

    def _make_enricher(self):
        config = EnrichmentConfig(
            endpoint="https://fake-api.com",
            deployment="test-model",
            api_key="test-key",
            max_retries=2,
            timeout=10
        )
        return ClaudeEnricher(config)

    def test_parse_json_direct(self):
        """Should parse valid JSON directly."""
        enricher = self._make_enricher()
        data = '{"summary": "Test summary", "intent": "general_inquiry"}'
        result = enricher._parse_json_response(data)
        assert result["summary"] == "Test summary"

    def test_parse_json_from_markdown_block(self):
        """Should extract JSON from markdown code blocks."""
        enricher = self._make_enricher()
        data = '```json\n{"summary": "Extracted", "intent": "complaint"}\n```'
        result = enricher._parse_json_response(data)
        assert result["summary"] == "Extracted"
        assert result["intent"] == "complaint"

    def test_parse_json_with_surrounding_text(self):
        """Should find JSON even with text before/after."""
        enricher = self._make_enricher()
        data = 'Here is the analysis:\n{"summary": "Found it"}\nEnd of response.'
        result = enricher._parse_json_response(data)
        assert result["summary"] == "Found it"

    def test_parse_json_returns_none_for_garbage(self):
        """Should return None for non-JSON content."""
        enricher = self._make_enricher()
        result = enricher._parse_json_response("This is not JSON at all")
        assert result is None

    def test_enrich_rejects_short_transcripts(self):
        """Should reject transcripts shorter than 10 chars."""
        enricher = self._make_enricher()
        result = enricher.enrich_transcript("call-001", "Hi")
        assert result.error == "Transcript too short"
        assert enricher.stats["errors"] == 1

    def test_enrich_rejects_empty_transcripts(self):
        """Should reject empty transcripts."""
        enricher = self._make_enricher()
        result = enricher.enrich_transcript("call-002", "")
        assert result.error == "Transcript too short"

    @patch("enrich_with_claude.requests.post")
    def test_successful_enrichment(self, mock_post, sample_enrichment_response):
        """Should extract all fields from a successful response."""
        enricher = self._make_enricher()

        mock_response = MagicMock()
        mock_response.status_code = 200
        mock_response.json.return_value = {
            "content": [{"type": "text", "text": json.dumps(sample_enrichment_response)}]
        }
        mock_post.return_value = mock_response

        result = enricher.enrich_transcript("call-003", "Customer called about order 12345. The X200 has a broken motor.")

        assert result.error is None
        assert result.summary is not None
        assert result.intent == "technical_support"
        assert '"negative"' in result.sentiment
        assert '"X200"' in result.products
        assert enricher.stats["success"] == 1

    @patch("enrich_with_claude.requests.post")
    def test_handles_rate_limiting(self, mock_post):
        """Should handle 429 responses and retry."""
        enricher = self._make_enricher()

        rate_limited = MagicMock()
        rate_limited.status_code = 429
        rate_limited.headers = {"Retry-After": "0.1"}

        success = MagicMock()
        success.status_code = 200
        success.json.return_value = {
            "content": [{"type": "text", "text": '{"summary": "After retry", "intent": "general_inquiry"}'}]
        }

        mock_post.side_effect = [rate_limited, success]

        result = enricher.enrich_transcript("call-004", "A transcript that is long enough to process")

        assert result.summary == "After retry"
        assert enricher.stats["rate_limited"] == 1

    @patch("enrich_with_claude.requests.post")
    def test_handles_timeout(self, mock_post):
        """Should handle request timeouts gracefully."""
        enricher = self._make_enricher()

        import requests
        mock_post.side_effect = requests.exceptions.Timeout("Connection timed out")

        result = enricher.enrich_transcript("call-005", "A transcript that is long enough to process")

        assert result.error is not None
        assert enricher.stats["errors"] == 1

    def test_stats_tracking(self):
        """Stats should accurately track operations."""
        enricher = self._make_enricher()
        assert enricher.stats["total"] == 0
        assert enricher.stats["success"] == 0
        assert enricher.stats["errors"] == 0
        assert enricher.stats["rate_limited"] == 0
        assert enricher.stats["retries"] == 0

    @patch("enrich_with_claude.requests.post")
    def test_sentiment_stored_as_json(self, mock_post):
        """Sentiment dict should be serialized as JSON string."""
        enricher = self._make_enricher()

        response_data = {
            "summary": "Test",
            "intent": "complaint",
            "sentiment": {"label": "negative", "score": 0.2},
            "products": [],
            "parts": [],
            "serial_numbers": [],
            "order_numbers": []
        }

        mock_response = MagicMock()
        mock_response.status_code = 200
        mock_response.json.return_value = {
            "content": [{"type": "text", "text": json.dumps(response_data)}]
        }
        mock_post.return_value = mock_response

        result = enricher.enrich_transcript("call-006", "A transcript long enough to be processed here")

        parsed_sentiment = json.loads(result.sentiment)
        assert parsed_sentiment["label"] == "negative"
        assert parsed_sentiment["score"] == 0.2
