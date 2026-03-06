"""Shared fixtures for all test modules."""
import os
import sys
import tempfile
import pytest
from pathlib import Path
from unittest.mock import MagicMock, patch

# Add all module directories to path
REPO_ROOT = Path(__file__).resolve().parent.parent
for subdir in ["meeting-transcriber", "transcription", "voice-sentiment", "ai-enrichment", "speech-to-text"]:
    sys.path.insert(0, str(REPO_ROOT / subdir))


@pytest.fixture
def tmp_audio_file(tmp_path):
    """Create a fake audio file for testing."""
    audio_file = tmp_path / "test_recording.m4a"
    audio_file.write_bytes(b"\x00" * 1024)
    return str(audio_file)


@pytest.fixture
def tmp_transcript_file(tmp_path):
    """Create a sample transcript file."""
    transcript = tmp_path / "transcript.txt"
    transcript.write_text(
        "[0.0s - 5.2s] Hello everyone, welcome to the meeting.\n"
        "[5.3s - 12.1s] Today we need to discuss the project timeline.\n"
        "[12.2s - 25.0s] The deadline is next Friday and we're behind schedule.\n"
        "[25.1s - 40.5s] Let's go through each team's status update.\n"
        "[40.6s - 60.0s] Engineering has completed the backend refactor.\n",
        encoding="utf-8"
    )
    return str(transcript)


@pytest.fixture
def sample_transcript_text():
    """Return a sample transcript string."""
    return (
        "Hello, I'm calling about my order number 12345. "
        "The product I received, the X200, has a broken motor. "
        "I need a replacement drive motor assembly. "
        "My serial number is SN-98765. "
        "I'm very frustrated because this is the second time this happened."
    )


@pytest.fixture
def sample_enrichment_response():
    """Return a sample Claude enrichment response."""
    return {
        "summary": "Customer called about a broken motor on their X200 unit.",
        "intent": "technical_support",
        "sentiment": {
            "label": "negative",
            "score": 0.3,
            "customer_emotion": "frustrated",
            "resolution": "unresolved"
        },
        "products": ["X200"],
        "parts": ["drive motor assembly"],
        "serial_numbers": ["SN-98765"],
        "order_numbers": ["12345"]
    }


@pytest.fixture
def mock_torch_cuda():
    """Mock torch.cuda to simulate GPU availability."""
    with patch("torch.cuda.is_available", return_value=False):
        yield
