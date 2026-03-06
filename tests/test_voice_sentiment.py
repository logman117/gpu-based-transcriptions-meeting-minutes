"""Tests for the voice sentiment analysis module."""
import sys
import json
import pytest
import numpy as np
from pathlib import Path
from unittest.mock import patch, MagicMock
from dataclasses import dataclass

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "voice-sentiment"))


class TestVoiceSentimentResult:
    """Tests for the VoiceSentimentResult dataclass."""

    def test_default_values(self):
        from voice_sentiment_analysis import VoiceSentimentResult
        result = VoiceSentimentResult(
            interaction_id="test-1",
            primary_emotion="neutral",
            confidence=0.0,
            all_emotions={},
            arousal=0.5,
            valence=0.5
        )
        assert result.error is None
        assert result.primary_emotion == "neutral"

    def test_error_field(self):
        from voice_sentiment_analysis import VoiceSentimentResult
        result = VoiceSentimentResult(
            interaction_id="test-2",
            primary_emotion="neutral",
            confidence=0.0,
            all_emotions={},
            arousal=0.5,
            valence=0.5,
            error="Audio too short"
        )
        assert result.error == "Audio too short"


class TestEmotionMapping:
    """Tests for the emotion-to-valence/arousal mapping."""

    def test_all_base_emotions_mapped(self):
        from voice_sentiment_analysis import VoiceSentimentAnalyzer
        mapping = VoiceSentimentAnalyzer.EMOTION_MAPPING

        for emotion in ["angry", "happy", "sad", "neutral", "fearful", "disgusted", "surprised"]:
            assert emotion in mapping, f"Missing mapping for: {emotion}"
            assert "valence" in mapping[emotion]
            assert "arousal" in mapping[emotion]

    def test_angry_has_high_arousal_low_valence(self):
        from voice_sentiment_analysis import VoiceSentimentAnalyzer
        mapping = VoiceSentimentAnalyzer.EMOTION_MAPPING["angry"]
        assert mapping["arousal"] >= 0.8
        assert mapping["valence"] <= 0.2

    def test_happy_has_high_valence(self):
        from voice_sentiment_analysis import VoiceSentimentAnalyzer
        mapping = VoiceSentimentAnalyzer.EMOTION_MAPPING["happy"]
        assert mapping["valence"] >= 0.8

    def test_sad_has_low_arousal(self):
        from voice_sentiment_analysis import VoiceSentimentAnalyzer
        mapping = VoiceSentimentAnalyzer.EMOTION_MAPPING["sad"]
        assert mapping["arousal"] <= 0.4

    def test_neutral_is_centered(self):
        from voice_sentiment_analysis import VoiceSentimentAnalyzer
        mapping = VoiceSentimentAnalyzer.EMOTION_MAPPING["neutral"]
        assert mapping["arousal"] == 0.5
        assert mapping["valence"] == 0.5

    def test_valence_arousal_within_bounds(self):
        """All values should be between 0 and 1."""
        from voice_sentiment_analysis import VoiceSentimentAnalyzer
        for emotion, values in VoiceSentimentAnalyzer.EMOTION_MAPPING.items():
            assert 0.0 <= values["valence"] <= 1.0, f"{emotion} valence out of bounds"
            assert 0.0 <= values["arousal"] <= 1.0, f"{emotion} arousal out of bounds"


class TestVoiceSentimentAnalyzer:
    """Tests for the VoiceSentimentAnalyzer class."""

    @patch("voice_sentiment_analysis.AutoModelForAudioClassification")
    @patch("voice_sentiment_analysis.AutoFeatureExtractor")
    @patch("voice_sentiment_analysis.torch")
    def _make_analyzer(self, mock_torch, mock_extractor_cls, mock_model_cls):
        """Helper to create an analyzer with mocked dependencies."""
        mock_torch.cuda.is_available.return_value = False
        mock_torch.cuda.amp.autocast.return_value.__enter__ = MagicMock()
        mock_torch.cuda.amp.autocast.return_value.__exit__ = MagicMock()
        mock_torch.no_grad.return_value.__enter__ = MagicMock()
        mock_torch.no_grad.return_value.__exit__ = MagicMock()
        mock_torch.randn.return_value = MagicMock()

        mock_model = MagicMock()
        mock_model.config.id2label = {0: "angry", 1: "happy", 2: "sad", 3: "neutral"}
        mock_model.config.label2id = {"angry": 0, "happy": 1, "sad": 2, "neutral": 3}
        mock_model_cls.from_pretrained.return_value = mock_model

        from voice_sentiment_analysis import VoiceSentimentAnalyzer
        analyzer = VoiceSentimentAnalyzer(device="cpu", use_fp16=False)
        return analyzer

    def test_initializes_with_cpu(self):
        """Should initialize without errors on CPU."""
        analyzer = self._make_analyzer()
        assert analyzer.device == "cpu"
        assert analyzer.use_fp16 is False

    def test_load_audio_returns_none_for_missing_file(self):
        """Should return None for nonexistent files."""
        analyzer = self._make_analyzer()
        result = analyzer.load_audio("/nonexistent/path/audio.mp3")
        assert result is None

    @patch("voice_sentiment_analysis.librosa")
    def test_load_audio_truncates_long_audio(self, mock_librosa):
        """Should truncate audio longer than max_audio_length."""
        analyzer = self._make_analyzer()
        analyzer.max_audio_length = 5
        analyzer.sample_rate = 16000
        analyzer.max_samples = 5 * 16000

        # Simulate 30 seconds of audio
        long_audio = np.zeros(30 * 16000)
        mock_librosa.load.return_value = (long_audio, 16000)

        result = analyzer.load_audio("test.mp3")

        assert result is not None
        assert len(result) == 5 * 16000  # Truncated to max

    def test_stats_start_at_zero(self):
        """All stats should start at zero."""
        analyzer = self._make_analyzer()
        assert analyzer.stats["total"] == 0
        assert analyzer.stats["success"] == 0
        assert analyzer.stats["errors"] == 0

    def test_analyze_single_handles_load_failure(self):
        """Should return error result when audio can't be loaded."""
        analyzer = self._make_analyzer()
        with patch.object(analyzer, "load_audio", return_value=None):
            result = analyzer.analyze_single("/bad/path.mp3", "call-001")

        assert result.error == "Failed to load audio"
        assert result.primary_emotion == "neutral"
        assert analyzer.stats["errors"] == 1
