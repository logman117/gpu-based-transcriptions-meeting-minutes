"""
AI Enrichment Pipeline using Claude Opus 4.5.

Enriches call transcripts with:
- Summary
- Intent classification (8 categories)
- Sentiment analysis (positive/negative/neutral + score + emotion + resolution)
- Products mentioned
- Parts mentioned
- Serial numbers
- Order numbers

Uses parallel workers with proper rate limit handling (respects Retry-After headers).
"""

import os
import sys
import json
import time
import requests
import argparse
import re
from pathlib import Path
from datetime import datetime, UTC
from typing import Optional, Dict, Tuple
from dataclasses import dataclass
from concurrent.futures import ThreadPoolExecutor, as_completed
import threading

from dotenv import load_dotenv
load_dotenv()


@dataclass
class EnrichmentConfig:
    """Configuration for enrichment pipeline."""
    endpoint: str
    deployment: str
    api_key: str
    max_workers: int = 25
    max_retries: int = 5
    timeout: int = 120


@dataclass
class EnrichmentResult:
    """Result from enrichment."""
    interaction_id: str
    summary: Optional[str] = None
    intent: Optional[str] = None
    sentiment: Optional[str] = None
    products: Optional[str] = None
    parts: Optional[str] = None
    serial_numbers: Optional[str] = None
    order_numbers: Optional[str] = None
    error: Optional[str] = None


class RateLimitHandler:
    """Thread-safe rate limit handler that respects Retry-After headers."""

    def __init__(self):
        self._lock = threading.Lock()
        self._retry_after = 0

    def should_wait(self) -> float:
        with self._lock:
            now = time.time()
            if now < self._retry_after:
                return self._retry_after - now
            return 0

    def set_retry_after(self, seconds: float):
        with self._lock:
            self._retry_after = time.time() + seconds

    def wait_if_needed(self):
        wait_time = self.should_wait()
        if wait_time > 0:
            print(f"  Rate limited, waiting {wait_time:.1f}s...")
            time.sleep(wait_time)


class ClaudeEnricher:
    """Enriches transcripts using Claude via the Anthropic API."""

    ENRICHMENT_PROMPT = """You are a JSON-only API. Analyze this customer service call transcript and return ONLY a JSON object with no other text.

Required JSON format:
{{
  "summary": "2-3 sentence summary of the call",
  "intent": "primary intent (product_inquiry|order_status|technical_support|complaint|return_request|parts_order|warranty_claim|general_inquiry)",
  "sentiment": {{
    "label": "positive|negative|neutral|mixed",
    "score": 0.0-1.0,
    "customer_emotion": "frustrated|satisfied|confused|angry|happy|neutral",
    "resolution": "resolved|unresolved|partial|unknown"
  }},
  "products": ["product names/models mentioned or empty array"],
  "parts": ["part numbers/names mentioned or empty array"],
  "serial_numbers": ["serial numbers mentioned or empty array"],
  "order_numbers": ["order/reference numbers mentioned or empty array"]
}}

Rules:
- Analyze the CUSTOMER's emotional state for sentiment
- Use empty arrays [] if nothing found for products/parts/serial_numbers/order_numbers
- Score: 0.0=very negative, 0.5=neutral, 1.0=very positive

Transcript:
{transcript}

Respond with ONLY the JSON object, starting with {{ and ending with }}"""

    def __init__(self, config: EnrichmentConfig):
        self.config = config
        self.rate_limiter = RateLimitHandler()
        self.stats = {
            "total": 0, "success": 0, "errors": 0,
            "rate_limited": 0, "retries": 0
        }
        self._stats_lock = threading.Lock()

    def _make_request(self, transcript: str) -> Tuple[Optional[Dict], Optional[str]]:
        """Make API request to Claude."""
        self.rate_limiter.wait_if_needed()

        headers = {
            "Content-Type": "application/json",
            "x-api-key": self.config.api_key,
            "anthropic-version": "2023-06-01"
        }
        payload = {
            "model": self.config.deployment,
            "messages": [
                {"role": "user", "content": self.ENRICHMENT_PROMPT.format(transcript=transcript[:15000])}
            ],
            "max_tokens": 2000,
            "temperature": 0
        }
        url = f"{self.config.endpoint.rstrip('/')}/v1/messages"

        for attempt in range(self.config.max_retries):
            try:
                response = requests.post(url, headers=headers, json=payload, timeout=self.config.timeout)

                if response.status_code == 429:
                    retry_after = float(response.headers.get("Retry-After", 30))
                    self.rate_limiter.set_retry_after(retry_after)
                    with self._stats_lock:
                        self.stats["rate_limited"] += 1
                        self.stats["retries"] += 1
                    self.rate_limiter.wait_if_needed()
                    continue

                if response.status_code != 200:
                    if attempt < self.config.max_retries - 1:
                        with self._stats_lock:
                            self.stats["retries"] += 1
                        time.sleep(2 ** attempt)
                        continue
                    return None, f"HTTP {response.status_code}: {response.text[:200]}"

                data = response.json()
                if "content" in data and isinstance(data["content"], list):
                    content = data["content"][0].get("text", "")
                elif "choices" in data:
                    content = data["choices"][0]["message"]["content"]
                else:
                    return None, f"Unexpected response format: {list(data.keys())}"

                parsed = self._parse_json_response(content)
                if parsed:
                    return parsed, None
                return None, "Failed to parse JSON from response"

            except requests.exceptions.Timeout:
                if attempt < self.config.max_retries - 1:
                    continue
                return None, "Request timeout"
            except Exception as e:
                if attempt < self.config.max_retries - 1:
                    time.sleep(2 ** attempt)
                    continue
                return None, str(e)[:100]

        return None, "Max retries exceeded"

    def _parse_json_response(self, content: str) -> Optional[Dict]:
        """Parse JSON from Claude's response, handling various formats."""
        content = content.strip()

        try:
            return json.loads(content)
        except json.JSONDecodeError:
            pass

        match = re.search(r"```(?:json)?\s*(\{[\s\S]*?\})\s*```", content)
        if match:
            try:
                return json.loads(match.group(1))
            except json.JSONDecodeError:
                pass

        start = content.find('{')
        end = content.rfind('}')
        if start != -1 and end != -1 and end > start:
            try:
                return json.loads(content[start:end+1])
            except json.JSONDecodeError:
                pass

        return None

    def enrich_transcript(self, interaction_id: str, transcript: str) -> EnrichmentResult:
        """Enrich a single transcript."""
        result = EnrichmentResult(interaction_id=interaction_id)

        if not transcript or len(transcript.strip()) < 10:
            result.error = "Transcript too short"
            with self._stats_lock:
                self.stats["total"] += 1
                self.stats["errors"] += 1
            return result

        data, error = self._make_request(transcript)

        with self._stats_lock:
            self.stats["total"] += 1

        if error:
            result.error = error
            with self._stats_lock:
                self.stats["errors"] += 1
            return result

        result.summary = data.get("summary")
        result.intent = data.get("intent")

        sentiment = data.get("sentiment")
        if sentiment:
            result.sentiment = json.dumps(sentiment) if isinstance(sentiment, dict) else json.dumps({"label": str(sentiment), "score": 0.5})

        for field in ["products", "parts", "serial_numbers", "order_numbers"]:
            value = data.get(field)
            if value and isinstance(value, list):
                setattr(result, field, json.dumps(value) if value else None)

        with self._stats_lock:
            self.stats["success"] += 1

        return result

    def print_stats(self):
        """Print enrichment statistics."""
        print("\n" + "=" * 60)
        print("ENRICHMENT STATISTICS")
        print("=" * 60)
        print(f"Total processed:  {self.stats['total']}")
        print(f"Successful:       {self.stats['success']}")
        print(f"Errors:           {self.stats['errors']}")
        print(f"Rate limited:     {self.stats['rate_limited']}")
        print(f"Total retries:    {self.stats['retries']}")
        if self.stats['total'] > 0:
            print(f"Success rate:     {self.stats['success'] / self.stats['total'] * 100:.1f}%")


def main():
    parser = argparse.ArgumentParser(description="Enrich transcripts with Claude")
    parser.add_argument("transcript", help="Path to transcript text file")
    parser.add_argument("--endpoint", default=os.getenv("CLAUDE_ENDPOINT", "https://api.anthropic.com"))
    parser.add_argument("--deployment", default=os.getenv("CLAUDE_DEPLOYMENT", "claude-opus-4-5"))
    parser.add_argument("--api-key", default=os.getenv("CLAUDE_API_KEY", ""))

    args = parser.parse_args()

    if not args.api_key:
        print("ERROR: API key required. Set CLAUDE_API_KEY env var or use --api-key")
        sys.exit(1)

    config = EnrichmentConfig(
        endpoint=args.endpoint,
        deployment=args.deployment,
        api_key=args.api_key
    )

    enricher = ClaudeEnricher(config)

    transcript = Path(args.transcript).read_text(encoding="utf-8")
    result = enricher.enrich_transcript("cli", transcript)

    if result.error:
        print(f"Error: {result.error}")
    else:
        print(f"\nSummary: {result.summary}")
        print(f"Intent: {result.intent}")
        print(f"Sentiment: {result.sentiment}")
        print(f"Products: {result.products}")
        print(f"Parts: {result.parts}")
        print(f"Serial Numbers: {result.serial_numbers}")
        print(f"Order Numbers: {result.order_numbers}")


if __name__ == "__main__":
    main()
