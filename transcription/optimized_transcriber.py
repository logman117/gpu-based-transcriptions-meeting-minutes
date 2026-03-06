"""
Optimized Transcriber with BatchedInferencePipeline.

Key optimizations based on faster-whisper best practices:
1. Uses BatchedInferencePipeline for long audio (>30s) - up to 12.5x faster
2. Uses direct transcribe for short audio (<30s) - avoids batching overhead
3. Smart language routing: English -> distil-large-v3, Other -> large-v3
4. Proper CUDA configuration with float16
5. VAD filtering enabled for silence skipping

References:
- https://github.com/SYSTRAN/faster-whisper
"""

import os
import sys
import time
import json
from pathlib import Path
from dataclasses import dataclass
from typing import Optional, Tuple
from datetime import datetime, UTC

import torch
from faster_whisper import WhisperModel, BatchedInferencePipeline

# Suppress HuggingFace symlink warnings on Windows
os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"


@dataclass
class TranscriptionRecord:
    """Result record from transcription."""
    interaction_id: str
    transcript_text: str = ""
    detected_language: str = None
    language_confidence: float = None
    created_at: str = None

    def __post_init__(self):
        if self.created_at is None:
            self.created_at = datetime.now(UTC).strftime("%Y-%m-%d %H:%M:%S")


class OptimizedTranscriber:
    """
    High-performance transcriber using BatchedInferencePipeline.

    Optimizations:
    - BatchedInferencePipeline for long audio (>30s): 2.8-12.5x faster
    - Direct transcribe for short audio: avoids batch overhead
    - Smart language routing: distil-large-v3 for English, large-v3 for others
    - Tiny model for fast language detection (~0.1s)
    - CUDA float16 for optimal GPU performance
    """

    # Threshold for switching to batched inference (seconds)
    BATCH_THRESHOLD_SECONDS = 30.0

    # English language codes
    ENGLISH_CODES = {'en', 'en-US', 'en-GB', 'en-AU', 'en-IN'}

    def __init__(
        self,
        device: str = "cuda",
        compute_type: str = "float16",
        batch_size: int = 16,
        use_batched: bool = True
    ):
        """
        Initialize optimized transcriber.

        Args:
            device: 'cuda' or 'cpu'
            compute_type: 'float16' (GPU), 'int8_float16' (GPU low mem), 'int8' (CPU)
            batch_size: Batch size for BatchedInferencePipeline (8-32 recommended)
            use_batched: Whether to use batched inference for long audio
        """
        self.device = device
        self.compute_type = compute_type
        self.batch_size = batch_size
        self.use_batched = use_batched

        # Validate CUDA
        if device == "cuda" and not torch.cuda.is_available():
            print("WARNING: CUDA not available, falling back to CPU")
            self.device = "cpu"
            self.compute_type = "int8"

        if self.device == "cuda":
            gpu_name = torch.cuda.get_device_name(0)
            vram_gb = torch.cuda.get_device_properties(0).total_memory / 1024**3
            print(f"GPU: {gpu_name} ({vram_gb:.1f} GB VRAM)")

        self._load_models()

        # Statistics
        self.stats = {
            "total": 0,
            "batched_calls": 0,
            "direct_calls": 0,
            "english_calls": 0,
            "multilingual_calls": 0,
            "total_audio_sec": 0.0,
            "total_process_sec": 0.0,
            "languages": {}
        }

    def _load_models(self):
        """Load all required models."""
        print("\nLoading models...")

        # 1. Language detector (tiny - very fast)
        print("  [1/4] Language detector (tiny)...")
        self.detector = WhisperModel(
            "tiny",
            device=self.device,
            compute_type=self.compute_type
        )

        # 2. English model (distil-large-v3 - optimized for English)
        print("  [2/4] English model (distil-large-v3)...")
        self.english_model = WhisperModel(
            "distil-large-v3",
            device=self.device,
            compute_type=self.compute_type
        )

        # 3. Multilingual model (large-v3 - best accuracy)
        print("  [3/4] Multilingual model (large-v3)...")
        self.multilingual_model = WhisperModel(
            "large-v3",
            device=self.device,
            compute_type=self.compute_type
        )

        # 4. Batched pipelines (wrap the models)
        print("  [4/4] Creating BatchedInferencePipelines...")
        if self.use_batched:
            self.english_batched = BatchedInferencePipeline(model=self.english_model)
            self.multilingual_batched = BatchedInferencePipeline(model=self.multilingual_model)
        else:
            self.english_batched = None
            self.multilingual_batched = None

        print("Models loaded.\n")

    def detect_language(self, audio_path: str) -> Tuple[str, float]:
        """
        Fast language detection using tiny model.

        Args:
            audio_path: Path to audio file

        Returns:
            Tuple of (language_code, confidence)
        """
        segments, info = self.detector.transcribe(
            audio_path,
            language=None,  # Auto-detect
            vad_filter=True
        )
        # Consume first segment to trigger detection
        try:
            next(iter(segments))
        except StopIteration:
            pass

        return info.language, info.language_probability

    def get_audio_duration(self, audio_path: str) -> float:
        """Get audio duration in seconds using the detector model."""
        _, info = self.detector.transcribe(
            audio_path,
            language="en",
            vad_filter=False
        )
        return info.duration

    def transcribe(
        self,
        audio_path: str,
        language: str = None,
        use_batched: bool = None
    ) -> Tuple[str, float]:
        """
        Transcribe audio with automatic optimization.

        For short audio (<30s): Uses direct model.transcribe()
        For long audio (>30s): Uses BatchedInferencePipeline

        Args:
            audio_path: Path to audio file
            language: Language code (None for auto-detect)
            use_batched: Override batched inference (None = auto)

        Returns:
            Tuple of (transcript_text, duration_seconds)
        """
        # Detect language if not specified
        if language is None:
            language, _ = self.detect_language(audio_path)

        # Select model based on language
        is_english = language in self.ENGLISH_CODES

        if is_english:
            model = self.english_model
            batched_pipeline = self.english_batched
            self.stats["english_calls"] += 1
        else:
            model = self.multilingual_model
            batched_pipeline = self.multilingual_batched
            self.stats["multilingual_calls"] += 1

        # Determine whether to use batched inference
        if use_batched is None:
            duration = self.get_audio_duration(audio_path)
            use_batched = duration > self.BATCH_THRESHOLD_SECONDS and self.use_batched

        # Transcribe
        if use_batched and batched_pipeline is not None:
            segments, info = batched_pipeline.transcribe(
                audio_path,
                language=language,
                batch_size=self.batch_size,
                vad_filter=True,
                vad_parameters={"min_silence_duration_ms": 500},
                chunk_length=25,
            )
            self.stats["batched_calls"] += 1
        else:
            segments, info = model.transcribe(
                audio_path,
                language=language,
                vad_filter=True,
                vad_parameters={"min_silence_duration_ms": 500},
                beam_size=5
            )
            self.stats["direct_calls"] += 1

        # Collect transcript
        transcript_parts = []
        for segment in segments:
            text = segment.text.strip()
            if text:
                transcript_parts.append(text)

        return " ".join(transcript_parts), info.duration

    def transcribe_file(
        self,
        audio_path: str,
        interaction_id: str
    ) -> Tuple[TranscriptionRecord, float, float, Optional[str]]:
        """
        Transcribe a file and return a record.

        Args:
            audio_path: Path to audio file
            interaction_id: Unique identifier for this audio

        Returns:
            Tuple of (record, duration, processing_time, error_or_none)
        """
        start_time = time.time()
        record = TranscriptionRecord(interaction_id=interaction_id)

        try:
            # Detect language
            language, confidence = self.detect_language(audio_path)
            record.detected_language = language
            record.language_confidence = confidence

            # Transcribe with routing
            transcript, duration = self.transcribe(audio_path, language=language)
            record.transcript_text = transcript

            processing_time = time.time() - start_time

            # Update stats
            self.stats["total"] += 1
            self.stats["total_audio_sec"] += duration
            self.stats["total_process_sec"] += processing_time
            self.stats["languages"][language] = self.stats["languages"].get(language, 0) + 1

            return record, duration, processing_time, None

        except Exception as e:
            self.stats["total"] += 1
            return record, 0, time.time() - start_time, str(e)

    def print_stats(self):
        """Print processing statistics."""
        print("\n" + "=" * 70)
        print("OPTIMIZED TRANSCRIPTION STATS")
        print("=" * 70)

        if self.stats["total_process_sec"] > 0:
            speed = self.stats["total_audio_sec"] / self.stats["total_process_sec"]
        else:
            speed = 0

        print(f"\nCalls Processed: {self.stats['total']}")
        print(f"  - Batched (>30s):   {self.stats['batched_calls']}")
        print(f"  - Direct (<30s):    {self.stats['direct_calls']}")

        print(f"\nModel Routing:")
        print(f"  - English (distil): {self.stats['english_calls']}")
        print(f"  - Multilingual:     {self.stats['multilingual_calls']}")

        print(f"\nPerformance:")
        print(f"  - Audio duration:   {self.stats['total_audio_sec']/60:.1f} min")
        print(f"  - Processing time:  {self.stats['total_process_sec']/60:.1f} min")
        print(f"  - Overall speed:    {speed:.1f}x real-time")

        print(f"\nLanguages:")
        for lang, count in sorted(self.stats["languages"].items(), key=lambda x: -x[1]):
            pct = count / self.stats["total"] * 100 if self.stats["total"] > 0 else 0
            print(f"  {lang:10} {count:4} ({pct:5.1f}%)")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Optimized transcription with BatchedInferencePipeline")
    parser.add_argument("audio", help="Path to audio file")
    parser.add_argument("--language", "-l", help="Language code (default: auto-detect)")
    parser.add_argument("--batch-size", type=int, default=16)

    args = parser.parse_args()

    transcriber = OptimizedTranscriber(
        device="cuda",
        compute_type="float16",
        batch_size=args.batch_size,
        use_batched=True
    )

    record, duration, proc_time, error = transcriber.transcribe_file(
        args.audio,
        interaction_id="cli"
    )

    if error:
        print(f"ERROR: {error}")
    else:
        speed = duration / proc_time if proc_time > 0 else 0
        print(f"\nLanguage: {record.detected_language} (confidence: {record.language_confidence:.2f})")
        print(f"Duration: {duration:.1f}s ({duration/60:.1f} min)")
        print(f"Processing: {proc_time:.1f}s ({speed:.0f}x real-time)")
        print(f"\nTranscript:\n{record.transcript_text[:500]}...")

    transcriber.print_stats()
