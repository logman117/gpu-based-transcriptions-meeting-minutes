"""
Smart Transcription Pipeline with Language Routing

Two-stage pipeline:
1. Fast language detection (Whisper tiny, ~0.1s)
2. Route to optimal model:
   - English --> distil-large-v3 (faster, English-optimized)
   - Other languages --> large-v3 (best multilingual)
"""

import os
import sys
import time
from pathlib import Path
from dataclasses import dataclass
from typing import Optional, Tuple
from datetime import datetime
import threading

import torch
from faster_whisper import WhisperModel


@dataclass
class TranscriptionRecord:
    """Result from transcription."""
    interaction_id: str
    transcript_text: str = ""
    detected_language: str = None
    language_confidence: float = None
    created_at: str = None

    def __post_init__(self):
        if self.created_at is None:
            self.created_at = datetime.utcnow().strftime("%Y-%m-%d %H:%M:%S")


class SmartTranscriber:
    """
    Two-stage transcription with smart language routing.

    Stage 1: Fast language detection with tiny model (~0.1s)
    Stage 2: Route to optimal model based on detected language
    """

    # English variants
    ENGLISH_CODES = {'en', 'en-US', 'en-GB', 'en-AU', 'en-IN'}

    def __init__(
        self,
        num_workers: int = 2,
        device: str = "cuda",
        compute_type: str = "float16"
    ):
        self.num_workers = num_workers
        self.device = device
        self.compute_type = compute_type

        # Check GPU
        if device == "cuda" and not torch.cuda.is_available():
            print("CUDA not available, falling back to CPU")
            self.device = "cpu"
            self.compute_type = "int8"

        if self.device == "cuda":
            gpu_name = torch.cuda.get_device_name(0)
            vram_gb = torch.cuda.get_device_properties(0).total_memory / 1024**3
            print(f"GPU: {gpu_name} ({vram_gb:.1f} GB VRAM)")

        # Load models
        print("\nLoading models for smart routing...")

        # Stage 1: Fast language detector (tiny model)
        print("  Loading language detector (tiny)...")
        self.detector = WhisperModel(
            "tiny",
            device=self.device,
            compute_type=self.compute_type
        )

        # Stage 2: Specialized models
        print("  Loading English model (distil-large-v3)...")
        self.english_model = WhisperModel(
            "distil-large-v3",
            device=self.device,
            compute_type=self.compute_type
        )

        print("  Loading multilingual model (large-v3)...")
        self.multilingual_model = WhisperModel(
            "large-v3",
            device=self.device,
            compute_type=self.compute_type
        )

        print("Models loaded.\n")

        # Thread safety
        self.detector_lock = threading.Lock()
        self.english_lock = threading.Lock()
        self.multilingual_lock = threading.Lock()

        # Statistics
        self.stats = {
            "total": 0,
            "success": 0,
            "errors": 0,
            "languages": {},
            "model_usage": {"english": 0, "multilingual": 0},
            "total_audio_duration": 0.0,
            "total_processing_time": 0.0
        }

    def detect_language(self, audio_path: str) -> Tuple[str, float]:
        """Fast language detection using tiny model."""
        with self.detector_lock:
            segments, info = self.detector.transcribe(
                audio_path,
                language=None,  # Auto-detect
                vad_filter=True
            )
            try:
                next(iter(segments))
            except StopIteration:
                pass

            return info.language, info.language_probability

    def transcribe_with_model(
        self,
        audio_path: str,
        language: str,
        use_english_model: bool
    ) -> Tuple[str, float]:
        """Transcribe using the appropriate model."""
        if use_english_model:
            lock = self.english_lock
            model = self.english_model
            self.stats["model_usage"]["english"] += 1
        else:
            lock = self.multilingual_lock
            model = self.multilingual_model
            self.stats["model_usage"]["multilingual"] += 1

        with lock:
            segments, info = model.transcribe(
                audio_path,
                language=language,
                vad_filter=True,
                vad_parameters={"min_silence_duration_ms": 500},
                beam_size=5
            )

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
        Transcribe a single file with smart routing.

        Returns:
            Tuple of (record, duration, processing_time, error_or_none)
        """
        start_time = time.time()
        record = TranscriptionRecord(interaction_id=interaction_id)

        try:
            # Stage 1: Detect language
            language, confidence = self.detect_language(audio_path)
            record.detected_language = language
            record.language_confidence = confidence

            # Stage 2: Route to optimal model
            is_english = language in self.ENGLISH_CODES

            transcript, duration = self.transcribe_with_model(
                audio_path,
                language,
                use_english_model=is_english
            )

            record.transcript_text = transcript

            # Update stats
            processing_time = time.time() - start_time
            self.stats["total"] += 1
            self.stats["success"] += 1
            self.stats["total_audio_duration"] += duration
            self.stats["total_processing_time"] += processing_time
            self.stats["languages"][language] = self.stats["languages"].get(language, 0) + 1

            return record, duration, processing_time, None

        except Exception as e:
            self.stats["total"] += 1
            self.stats["errors"] += 1
            return record, 0, time.time() - start_time, str(e)

    def print_stats(self):
        """Print processing statistics."""
        print("\n" + "=" * 70)
        print("SMART TRANSCRIPTION COMPLETE")
        print("=" * 70)

        if self.stats["total_processing_time"] > 0:
            speed = self.stats["total_audio_duration"] / self.stats["total_processing_time"]
        else:
            speed = 0

        print(f"\nProcessing Summary:")
        print(f"  Total calls:        {self.stats['total']}")
        print(f"  Successful:         {self.stats['success']}")
        print(f"  Errors:             {self.stats['errors']}")

        print(f"\nPerformance:")
        print(f"  Audio duration:     {self.stats['total_audio_duration']/60:.1f} minutes")
        print(f"  Processing time:    {self.stats['total_processing_time']/60:.1f} minutes")
        print(f"  Overall speed:      {speed:.1f}x real-time")

        print(f"\nModel Routing:")
        print(f"  English (distil):   {self.stats['model_usage']['english']} calls")
        print(f"  Multilingual:       {self.stats['model_usage']['multilingual']} calls")

        print(f"\nLanguages Detected:")
        for lang, count in sorted(self.stats["languages"].items(), key=lambda x: -x[1]):
            pct = count / self.stats["success"] * 100 if self.stats["success"] > 0 else 0
            print(f"  {lang:10} {count:4} ({pct:5.1f}%)")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(
        description="Smart transcription with language routing"
    )
    parser.add_argument("audio", help="Path to audio file")
    parser.add_argument("--workers", type=int, default=2)

    args = parser.parse_args()

    transcriber = SmartTranscriber(
        num_workers=args.workers,
        device="cuda",
        compute_type="float16"
    )

    record, duration, proc_time, error = transcriber.transcribe_file(
        args.audio,
        interaction_id="cli"
    )

    if error:
        print(f"ERROR: {error}")
    else:
        speed = duration / proc_time if proc_time > 0 else 0
        is_en = record.detected_language in SmartTranscriber.ENGLISH_CODES
        model = "distil-large-v3" if is_en else "large-v3"
        print(f"\nLanguage: {record.detected_language} ({record.language_confidence:.2f}) -> {model}")
        print(f"Duration: {duration:.1f}s | Speed: {speed:.0f}x real-time")
        print(f"\nTranscript:\n{record.transcript_text[:500]}...")

    transcriber.print_stats()
