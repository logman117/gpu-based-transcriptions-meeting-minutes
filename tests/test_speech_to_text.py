"""Tests for the Azure Speech-to-Text module.

Note: azure.cognitiveservices.speech is an optional dependency.
These tests mock the Azure SDK import to run without it installed.
"""
import sys
import os
import re
import pytest
from pathlib import Path
from unittest.mock import patch, MagicMock
import types


@pytest.fixture(autouse=True)
def mock_azure_sdk():
    """Mock the Azure Speech SDK so tests run without it installed."""
    mock_speechsdk = MagicMock()
    mock_speechsdk.PropertyId.SpeechServiceConnection_LanguageIdMode = "LanguageIdMode"
    mock_speechsdk.ResultReason.RecognizedSpeech = "RecognizedSpeech"

    # Build the module hierarchy
    azure_mod = types.ModuleType("azure")
    azure_cog = types.ModuleType("azure.cognitiveservices")
    azure_speech = types.ModuleType("azure.cognitiveservices.speech")

    # Copy all mock attributes to the speech module
    for attr in dir(mock_speechsdk):
        if not attr.startswith("_"):
            setattr(azure_speech, attr, getattr(mock_speechsdk, attr))

    azure_mod.cognitiveservices = azure_cog
    azure_cog.speech = azure_speech

    with patch.dict(sys.modules, {
        "azure": azure_mod,
        "azure.cognitiveservices": azure_cog,
        "azure.cognitiveservices.speech": azure_speech,
    }):
        # Force reimport of speech_to_text
        stt_path = str(Path(__file__).resolve().parent.parent / "speech-to-text")
        if stt_path not in sys.path:
            sys.path.insert(0, stt_path)

        # Remove cached import if any
        if "speech_to_text" in sys.modules:
            del sys.modules["speech_to_text"]

        import speech_to_text
        yield speech_to_text

        # Clean up
        if "speech_to_text" in sys.modules:
            del sys.modules["speech_to_text"]


class TestSpeechToTextConfig:
    """Tests for speech-to-text configuration."""

    def test_supported_languages_count(self, mock_azure_sdk):
        assert len(mock_azure_sdk.SUPPORTED_LANGUAGES) == 10

    def test_supported_languages_include_english(self, mock_azure_sdk):
        assert "en-US" in mock_azure_sdk.SUPPORTED_LANGUAGES

    def test_supported_languages_include_european(self, mock_azure_sdk):
        """Should include major European languages."""
        expected = ["en-US", "fr-FR", "de-DE", "nl-NL", "es-ES",
                    "it-IT", "pl-PL", "sv-SE", "da-DK", "hu-HU"]
        for lang in expected:
            assert lang in mock_azure_sdk.SUPPORTED_LANGUAGES, f"Missing: {lang}"

    def test_language_format_is_bcp47(self, mock_azure_sdk):
        """All language codes should follow xx-XX BCP 47 format."""
        pattern = re.compile(r'^[a-z]{2}-[A-Z]{2}$')
        for lang in mock_azure_sdk.SUPPORTED_LANGUAGES:
            assert pattern.match(lang), f"Invalid format: {lang}"

    def test_requires_api_key(self, mock_azure_sdk):
        """transcribe() should raise if no API key is set."""
        mock_azure_sdk.AZURE_SPEECH_KEY = ""
        with pytest.raises(ValueError, match="AZURE_SPEECH_KEY"):
            mock_azure_sdk.transcribe("test.wav")

    def test_default_region_is_set(self, mock_azure_sdk):
        """Default region should be a non-empty string."""
        assert isinstance(mock_azure_sdk.AZURE_SPEECH_REGION, str)
        assert len(mock_azure_sdk.AZURE_SPEECH_REGION) > 0
