"""Tests for the transcription engines (optimized, smart, batch)."""
import sys
import time
import pytest
from pathlib import Path
from unittest.mock import patch, MagicMock, PropertyMock
from dataclasses import dataclass

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "transcription"))


class TestOptimizedTranscriber:
    """Tests for the OptimizedTranscriber class."""

    @patch("optimized_transcriber.WhisperModel")
    @patch("optimized_transcriber.BatchedInferencePipeline")
    @patch("optimized_transcriber.torch")
    def _make_transcriber(self, mock_torch, mock_batched_cls, mock_model_cls, cuda=False):
        """Helper to create a transcriber with mocked dependencies."""
        mock_torch.cuda.is_available.return_value = cuda
        if cuda:
            mock_torch.cuda.get_device_name.return_value = "NVIDIA RTX 5090"
            props = MagicMock()
            props.total_memory = 32 * 1024**3
            mock_torch.cuda.get_device_properties.return_value = props

        from optimized_transcriber import OptimizedTranscriber
        t = OptimizedTranscriber(device="cuda" if cuda else "cpu", compute_type="int8")
        return t, mock_model_cls, mock_batched_cls

    def test_falls_back_to_cpu_when_no_cuda(self):
        """Should use CPU and int8 when CUDA is unavailable."""
        t, mock_model, _ = self._make_transcriber(cuda=False)
        assert t.device == "cpu"
        assert t.compute_type == "int8"

    def test_loads_three_models(self):
        """Should load tiny (detector), distil-large-v3 (English), and large-v3 (multilingual)."""
        t, mock_model, _ = self._make_transcriber(cuda=False)
        model_names = [call[0][0] for call in mock_model.call_args_list]
        assert "tiny" in model_names
        assert "distil-large-v3" in model_names
        assert "large-v3" in model_names

    def test_english_codes_set(self):
        """Should recognize common English language codes."""
        t, _, _ = self._make_transcriber(cuda=False)
        assert "en" in t.ENGLISH_CODES
        assert "en-US" in t.ENGLISH_CODES
        assert "en-GB" in t.ENGLISH_CODES
        assert "fr" not in t.ENGLISH_CODES

    def test_batch_threshold_is_30_seconds(self):
        """Threshold for switching to batched inference should be 30s."""
        t, _, _ = self._make_transcriber(cuda=False)
        assert t.BATCH_THRESHOLD_SECONDS == 30.0

    def test_stats_initialized_to_zero(self):
        """All stats counters should start at zero."""
        t, _, _ = self._make_transcriber(cuda=False)
        assert t.stats["total"] == 0
        assert t.stats["batched_calls"] == 0
        assert t.stats["direct_calls"] == 0
        assert t.stats["english_calls"] == 0
        assert t.stats["multilingual_calls"] == 0
        assert t.stats["total_audio_sec"] == 0.0

    def test_detect_language_uses_tiny_model(self):
        """Language detection should use the tiny model."""
        t, _, _ = self._make_transcriber(cuda=False)

        mock_info = MagicMock(language="fr", language_probability=0.92)
        t.detector.transcribe.return_value = (iter([MagicMock()]), mock_info)

        lang, conf = t.detect_language("test.mp3")

        assert lang == "fr"
        assert conf == 0.92
        t.detector.transcribe.assert_called_once()

    def test_transcribe_routes_english_to_distil(self):
        """English audio should be routed to the distil-large-v3 model."""
        t, _, _ = self._make_transcriber(cuda=False)

        seg = MagicMock(text="Hello world")
        mock_info = MagicMock(duration=10.0)
        t.english_model.transcribe.return_value = (iter([seg]), mock_info)

        transcript, duration = t.transcribe("test.mp3", language="en", use_batched=False)

        assert "Hello world" in transcript
        assert t.stats["english_calls"] == 1
        assert t.stats["multilingual_calls"] == 0

    def test_transcribe_routes_french_to_multilingual(self):
        """Non-English audio should be routed to the large-v3 model."""
        t, _, _ = self._make_transcriber(cuda=False)

        seg = MagicMock(text="Bonjour le monde")
        mock_info = MagicMock(duration=10.0)
        t.multilingual_model.transcribe.return_value = (iter([seg]), mock_info)

        transcript, duration = t.transcribe("test.mp3", language="fr", use_batched=False)

        assert "Bonjour le monde" in transcript
        assert t.stats["multilingual_calls"] == 1
        assert t.stats["english_calls"] == 0

    def test_transcribe_file_returns_record_with_language(self):
        """transcribe_file should return a record with detected language."""
        t, _, _ = self._make_transcriber(cuda=False)

        # Mock detect_language to return actual values (not MagicMock objects)
        t.detect_language = MagicMock(return_value=("de", 0.88))

        # Mock get_audio_duration for the auto batched check
        t.get_audio_duration = MagicMock(return_value=15.0)

        # Mock transcription on multilingual model (de -> large-v3)
        seg = MagicMock(text="Hallo Welt")
        mock_info_transcribe = MagicMock(duration=15.0)
        t.multilingual_model.transcribe.return_value = (iter([seg]), mock_info_transcribe)

        record, duration, proc_time, error = t.transcribe_file("test.mp3", "call-001")

        assert error is None
        assert record.detected_language == "de"
        assert record.language_confidence == 0.88
        assert "Hallo Welt" in record.transcript_text
        assert duration == 15.0
        assert proc_time >= 0  # May be 0.0 with mocked instant calls

    def test_transcribe_file_handles_errors(self):
        """transcribe_file should return error string on exception."""
        t, _, _ = self._make_transcriber(cuda=False)

        t.detector.transcribe.side_effect = RuntimeError("Model failed")

        record, duration, proc_time, error = t.transcribe_file("bad.mp3", "call-002")

        assert error is not None
        assert "Model failed" in error
        assert duration == 0


class TestTranscriptionRecord:
    """Tests for the TranscriptionRecord dataclass."""

    def test_auto_sets_created_at(self):
        from optimized_transcriber import TranscriptionRecord
        record = TranscriptionRecord(interaction_id="test-1")
        assert record.created_at is not None
        assert "20" in record.created_at  # starts with year

    def test_fields_default_to_none(self):
        from optimized_transcriber import TranscriptionRecord
        record = TranscriptionRecord(interaction_id="test-2")
        assert record.transcript_text == ""
        assert record.detected_language is None
        assert record.language_confidence is None


class TestSmartTranscriber:
    """Tests for the SmartTranscriber class."""

    @patch("smart_transcribe.WhisperModel")
    @patch("smart_transcribe.torch")
    def test_thread_safe_locks_created(self, mock_torch, mock_model):
        """Should create thread locks for each model."""
        mock_torch.cuda.is_available.return_value = False
        from smart_transcribe import SmartTranscriber
        t = SmartTranscriber(device="cpu", compute_type="int8")

        assert t.detector_lock is not None
        assert t.english_lock is not None
        assert t.multilingual_lock is not None

    @patch("smart_transcribe.WhisperModel")
    @patch("smart_transcribe.torch")
    def test_stats_track_model_usage(self, mock_torch, mock_model):
        """Stats should separately track English vs multilingual usage."""
        mock_torch.cuda.is_available.return_value = False
        from smart_transcribe import SmartTranscriber
        t = SmartTranscriber(device="cpu", compute_type="int8")

        assert t.stats["model_usage"]["english"] == 0
        assert t.stats["model_usage"]["multilingual"] == 0


class TestBatchTranscriber:
    """Tests for the BatchTranscriber class."""

    @patch("batch_transcribe.WhisperModel")
    @patch("batch_transcribe.torch")
    def test_creates_model_pool(self, mock_torch, mock_model):
        """Should create the requested number of model instances."""
        mock_torch.cuda.is_available.return_value = False
        from batch_transcribe import BatchTranscriber
        t = BatchTranscriber(model_size="tiny", num_workers=3, device="cpu", compute_type="int8")

        assert len(t.models) == 3
        assert len(t.model_locks) == 3

    @patch("batch_transcribe.WhisperModel")
    @patch("batch_transcribe.torch")
    def test_auto_scales_workers_by_vram(self, mock_torch, mock_model):
        """Should reduce workers if VRAM can't fit them all."""
        mock_torch.cuda.is_available.return_value = True
        mock_torch.cuda.get_device_name.return_value = "Test GPU"
        props = MagicMock()
        props.total_memory = 8 * 1024**3  # 8GB -> max 2 large-v3 instances
        mock_torch.cuda.get_device_properties.return_value = props

        from batch_transcribe import BatchTranscriber
        t = BatchTranscriber(model_size="large-v3", num_workers=10, device="cuda", compute_type="float16")

        assert t.num_workers == 2  # 8GB // 4GB per instance

    @patch("batch_transcribe.WhisperModel")
    @patch("batch_transcribe.torch")
    def test_transcription_result_dataclass(self, mock_torch, mock_model):
        """TranscriptionResult should hold all expected fields."""
        from batch_transcribe import TranscriptionResult
        result = TranscriptionResult(
            interaction_id="test-1",
            transcript_text="Hello",
            detected_language="en",
            language_confidence=0.99,
            duration_seconds=30.0,
            processing_time=2.5,
            model_used="large-v3",
            success=True
        )
        assert result.interaction_id == "test-1"
        assert result.success is True
        assert result.error is None
