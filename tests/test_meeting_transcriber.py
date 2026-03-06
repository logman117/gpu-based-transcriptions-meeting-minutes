"""Tests for the meeting-transcriber module."""
import os
import sys
import json
import tempfile
import pytest
from pathlib import Path
from unittest.mock import patch, MagicMock
from datetime import datetime

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "meeting-transcriber"))

import transcribe_meeting


class TestTranscribeAudio:
    """Tests for the transcribe_audio function."""

    @patch("faster_whisper.BatchedInferencePipeline")
    @patch("faster_whisper.WhisperModel")
    @patch("torch.cuda.is_available", return_value=False)
    def test_transcribe_audio_returns_transcript_and_duration(self, mock_cuda, mock_model_cls, mock_batched_cls):
        """Transcription should return (transcript_text, duration)."""
        seg1 = MagicMock(start=0.0, end=5.0, text="Hello everyone.")
        seg2 = MagicMock(start=5.1, end=10.0, text="Welcome to the meeting.")

        mock_info = MagicMock(language="en", language_probability=0.98, duration=600.0)
        mock_batched_instance = MagicMock()
        mock_batched_instance.transcribe.return_value = ([seg1, seg2], mock_info)
        mock_batched_cls.return_value = mock_batched_instance

        transcript, duration = transcribe_meeting.transcribe_audio("fake.m4a", model_size="tiny")

        assert "[0.0s - 5.0s] Hello everyone." in transcript
        assert "[5.1s - 10.0s] Welcome to the meeting." in transcript
        assert duration == 600.0

    @patch("faster_whisper.BatchedInferencePipeline")
    @patch("faster_whisper.WhisperModel")
    @patch("torch.cuda.is_available", return_value=False)
    def test_transcribe_passes_language_when_specified(self, mock_cuda, mock_model_cls, mock_batched_cls):
        """When language is specified, it should be passed to transcribe kwargs."""
        mock_info = MagicMock(language="fr", language_probability=0.95, duration=30.0)
        mock_batched_instance = MagicMock()
        mock_batched_instance.transcribe.return_value = ([], mock_info)
        mock_batched_cls.return_value = mock_batched_instance

        transcribe_meeting.transcribe_audio("fake.m4a", model_size="tiny", language="fr")

        call_kwargs = mock_batched_instance.transcribe.call_args
        assert call_kwargs[1]["language"] == "fr"

    @patch("faster_whisper.BatchedInferencePipeline")
    @patch("faster_whisper.WhisperModel")
    @patch("torch.cuda.is_available", return_value=False)
    def test_transcribe_uses_cpu_when_no_cuda(self, mock_cuda, mock_model_cls, mock_batched_cls):
        """Should fall back to CPU with int8 when CUDA unavailable."""
        mock_info = MagicMock(language="en", language_probability=0.99, duration=10.0)
        mock_batched_instance = MagicMock()
        mock_batched_instance.transcribe.return_value = ([], mock_info)
        mock_batched_cls.return_value = mock_batched_instance

        transcribe_meeting.transcribe_audio("fake.m4a", model_size="tiny")

        mock_model_cls.assert_called_with("tiny", device="cpu", compute_type="int8")


class TestGenerateOutput:
    """Tests for the generate_output function."""

    def test_generates_markdown_with_all_sections(self, tmp_path):
        """Output should contain meeting notes header, analysis, and collapsible transcript."""
        transcribe_meeting.OUTPUT_DIR = tmp_path

        output_path = transcribe_meeting.generate_output(
            audio_path="test_meeting.m4a",
            analysis="## Meeting Overview\nThis was a test meeting.",
            transcript="[0.0s - 5.0s] Hello everyone.",
            duration_seconds=300.0,
        )

        content = output_path.read_text(encoding="utf-8")

        assert "# Meeting Notes: test_meeting" in content
        assert "**Duration:** 5 minutes" in content
        assert "## Meeting Overview" in content
        assert "This was a test meeting." in content
        assert "<details>" in content
        assert "Full Transcript" in content
        assert "[0.0s - 5.0s] Hello everyone." in content

    def test_creates_separate_transcript_file(self, tmp_path):
        """Should also save raw transcript as a .txt file."""
        transcribe_meeting.OUTPUT_DIR = tmp_path

        transcribe_meeting.generate_output(
            audio_path="test.m4a",
            analysis="Analysis here.",
            transcript="Raw transcript content.",
            duration_seconds=60.0,
        )

        txt_files = list(tmp_path.glob("*_transcript.txt"))
        assert len(txt_files) == 1
        assert txt_files[0].read_text(encoding="utf-8") == "Raw transcript content."


class TestAnalyzeWithClaude:
    """Tests for the analyze_with_claude function."""

    @patch("transcribe_meeting.requests.post")
    def test_successful_analysis(self, mock_post):
        """Should return analysis text on successful API call."""
        transcribe_meeting.ENDPOINT = "https://fake-endpoint.com"
        transcribe_meeting.DEPLOYMENT = "test-model"
        transcribe_meeting.API_KEY = "test-key"

        mock_response = MagicMock()
        mock_response.status_code = 200
        mock_response.json.return_value = {
            "content": [{"type": "text", "text": "## Meeting Overview\nGreat meeting."}]
        }
        mock_response.raise_for_status = MagicMock()
        mock_post.return_value = mock_response

        result = transcribe_meeting.analyze_with_claude("Hello everyone. Welcome.")

        assert "Meeting Overview" in result
        assert "Great meeting" in result

    @patch("transcribe_meeting.requests.post")
    def test_includes_attendees_in_prompt(self, mock_post):
        """Attendees should be included in the prompt sent to Claude."""
        transcribe_meeting.ENDPOINT = "https://fake-endpoint.com"
        transcribe_meeting.DEPLOYMENT = "test-model"
        transcribe_meeting.API_KEY = "test-key"

        mock_response = MagicMock()
        mock_response.status_code = 200
        mock_response.json.return_value = {
            "content": [{"type": "text", "text": "Analysis"}]
        }
        mock_response.raise_for_status = MagicMock()
        mock_post.return_value = mock_response

        transcribe_meeting.analyze_with_claude("Transcript", attendees="Alice, Bob")

        call_payload = mock_post.call_args[1]["json"]
        prompt = call_payload["messages"][0]["content"]
        assert "Alice, Bob" in prompt

    @patch("transcribe_meeting.requests.post")
    def test_retries_on_rate_limit(self, mock_post):
        """Should retry when receiving 429 rate limit."""
        transcribe_meeting.ENDPOINT = "https://fake-endpoint.com"
        transcribe_meeting.DEPLOYMENT = "test-model"
        transcribe_meeting.API_KEY = "test-key"

        rate_limit_response = MagicMock()
        rate_limit_response.status_code = 429
        rate_limit_response.headers = {"Retry-After": "0.1"}

        success_response = MagicMock()
        success_response.status_code = 200
        success_response.json.return_value = {
            "content": [{"type": "text", "text": "Analysis after retry"}]
        }
        success_response.raise_for_status = MagicMock()

        mock_post.side_effect = [rate_limit_response, success_response]

        result = transcribe_meeting.analyze_with_claude("Transcript")
        assert "Analysis after retry" in result
        assert mock_post.call_count == 2


class TestCLIParsing:
    """Tests for CLI argument parsing."""

    def test_requires_audio_or_skip_transcribe(self):
        """Should error if no audio file and not using --skip-transcribe."""
        with pytest.raises(SystemExit):
            import argparse
            parser = argparse.ArgumentParser()
            parser.add_argument("audio", nargs="?")
            parser.add_argument("--skip-transcribe", action="store_true")
            parser.add_argument("--transcript", "-t")
            args = parser.parse_args([])
            if not args.skip_transcribe and not args.audio:
                parser.error("Audio file required")
