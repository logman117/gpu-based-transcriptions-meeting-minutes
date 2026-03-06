"""
Batch Transcription Pipeline

Features:
- Auto language detection with smart model routing
- Parallel transcription using multiple GPU model instances
- Progress tracking and benchmarking
"""

import os
import sys
import time
from pathlib import Path
from dataclasses import dataclass
from typing import Optional, List, Dict, Tuple
from concurrent.futures import ThreadPoolExecutor, as_completed
import threading

import torch
from faster_whisper import WhisperModel


@dataclass
class TranscriptionResult:
    """Result of a single transcription."""
    interaction_id: str
    transcript_text: str
    detected_language: str
    language_confidence: float
    duration_seconds: float
    processing_time: float
    model_used: str
    success: bool
    error: Optional[str] = None


class BatchTranscriber:
    """
    High-performance batch transcriber for audio files.

    Optimizations:
    - CUDA with float16 for maximum GPU throughput
    - Language detection on first 30 seconds (fast)
    - Parallel processing with multiple model instances
    - Automatic VRAM-based worker scaling
    """

    ENGLISH_LANGUAGES = {'en', 'en-US', 'en-GB', 'en-AU'}

    def __init__(
        self,
        model_size: str = "large-v3",
        num_workers: int = 2,
        device: str = "cuda",
        compute_type: str = "float16"
    ):
        self.model_size = model_size
        self.num_workers = num_workers
        self.device = device
        self.compute_type = compute_type

        if device == "cuda" and not torch.cuda.is_available():
            print("CUDA not available, falling back to CPU")
            self.device = "cpu"
            self.compute_type = "int8"

        if self.device == "cuda":
            gpu_name = torch.cuda.get_device_name(0)
            vram_gb = torch.cuda.get_device_properties(0).total_memory / 1024**3
            print(f"GPU: {gpu_name} ({vram_gb:.1f} GB VRAM)")

            # Auto-scale workers based on VRAM (~4GB per large-v3 instance)
            max_workers = int(vram_gb // 4)
            if num_workers > max_workers:
                print(f"Warning: Reducing workers from {num_workers} to {max_workers} based on VRAM")
                self.num_workers = max_workers

        # Model pool
        self.models: List[WhisperModel] = []
        self.model_locks: List[threading.Lock] = []
        self._init_model_pool()

        self.stats = {
            "total_processed": 0,
            "total_duration": 0.0,
            "total_processing_time": 0.0,
            "languages": {},
            "errors": 0
        }

    def _init_model_pool(self):
        """Initialize pool of model instances for parallel processing."""
        print(f"Loading {self.num_workers} model instance(s)...")
        for i in range(self.num_workers):
            print(f"  Loading model {i+1}/{self.num_workers}...")
            model = WhisperModel(
                self.model_size,
                device=self.device,
                compute_type=self.compute_type,
                num_workers=2
            )
            self.models.append(model)
            self.model_locks.append(threading.Lock())
        print(f"Model pool ready.")

    def _get_available_model(self) -> Tuple[int, WhisperModel]:
        """Get an available model from the pool."""
        while True:
            for i, lock in enumerate(self.model_locks):
                if lock.acquire(blocking=False):
                    return i, self.models[i]
            time.sleep(0.01)

    def _release_model(self, index: int):
        """Release a model back to the pool."""
        self.model_locks[index].release()

    def detect_language(self, audio_path: str, model: WhisperModel) -> Tuple[str, float]:
        """Detect language from audio."""
        segments, info = model.transcribe(
            audio_path,
            language=None,
            vad_filter=True,
            vad_parameters={"min_silence_duration_ms": 500}
        )
        try:
            next(iter(segments))
        except StopIteration:
            pass
        return info.language, info.language_probability

    def transcribe_file(
        self,
        audio_path: str,
        interaction_id: str,
        language: Optional[str] = None
    ) -> TranscriptionResult:
        """Transcribe a single audio file."""
        start_time = time.time()
        model_idx, model = self._get_available_model()

        try:
            detected_language = language
            language_confidence = 1.0

            if language is None:
                detected_language, language_confidence = self.detect_language(audio_path, model)

            segments, info = model.transcribe(
                audio_path,
                language=detected_language,
                vad_filter=True,
                vad_parameters={"min_silence_duration_ms": 500},
                beam_size=5
            )

            transcript_parts = []
            for segment in segments:
                text = segment.text.strip()
                if text:
                    transcript_parts.append(text)

            transcript_text = " ".join(transcript_parts)
            processing_time = time.time() - start_time

            self.stats["total_processed"] += 1
            self.stats["total_duration"] += info.duration
            self.stats["total_processing_time"] += processing_time
            lang_key = detected_language or "unknown"
            self.stats["languages"][lang_key] = self.stats["languages"].get(lang_key, 0) + 1

            return TranscriptionResult(
                interaction_id=interaction_id,
                transcript_text=transcript_text,
                detected_language=detected_language,
                language_confidence=language_confidence,
                duration_seconds=info.duration,
                processing_time=processing_time,
                model_used=self.model_size,
                success=True
            )

        except Exception as e:
            self.stats["errors"] += 1
            return TranscriptionResult(
                interaction_id=interaction_id,
                transcript_text="",
                detected_language="",
                language_confidence=0.0,
                duration_seconds=0.0,
                processing_time=time.time() - start_time,
                model_used=self.model_size,
                success=False,
                error=str(e)
            )
        finally:
            self._release_model(model_idx)

    def transcribe_batch(
        self,
        files: List[Dict],
        progress_callback=None
    ) -> List[TranscriptionResult]:
        """
        Transcribe a batch of files in parallel.

        Args:
            files: List of dicts with 'audio_path' and 'interaction_id' keys
            progress_callback: Optional callback(completed, total, result)
        """
        results = []
        total = len(files)
        completed = 0

        print(f"\nTranscribing {total} files with {self.num_workers} parallel workers...")
        print("-" * 60)

        with ThreadPoolExecutor(max_workers=self.num_workers) as executor:
            futures = {
                executor.submit(
                    self.transcribe_file,
                    f["audio_path"],
                    f["interaction_id"]
                ): f for f in files
            }

            for future in as_completed(futures):
                result = future.result()
                results.append(result)
                completed += 1

                status = "OK" if result.success else f"FAIL: {result.error}"
                speed = result.duration_seconds / result.processing_time if result.processing_time > 0 else 0
                print(f"[{completed}/{total}] {result.interaction_id[:12]}... "
                      f"| {result.detected_language or 'N/A':5} "
                      f"| {result.duration_seconds:5.1f}s "
                      f"| {speed:4.1f}x RT "
                      f"| {status}")

                if progress_callback:
                    progress_callback(completed, total, result)

        return results

    def print_stats(self):
        """Print processing statistics."""
        print("\n" + "=" * 60)
        print("BATCH TRANSCRIPTION COMPLETE")
        print("=" * 60)

        if self.stats["total_processing_time"] > 0:
            overall_speed = self.stats["total_duration"] / self.stats["total_processing_time"]
        else:
            overall_speed = 0

        print(f"Total files processed: {self.stats['total_processed']}")
        print(f"Total audio duration:  {self.stats['total_duration']/60:.1f} minutes")
        print(f"Total processing time: {self.stats['total_processing_time']/60:.1f} minutes")
        print(f"Overall speed:         {overall_speed:.1f}x real-time")
        print(f"Errors:                {self.stats['errors']}")
        print(f"\nLanguages detected:")
        for lang, count in sorted(self.stats["languages"].items(), key=lambda x: -x[1]):
            print(f"  {lang}: {count}")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Batch transcribe audio files")
    subparsers = parser.add_subparsers(dest="command")

    # Single file
    file_parser = subparsers.add_parser("file", help="Transcribe a single file")
    file_parser.add_argument("input", help="Audio file path")
    file_parser.add_argument("-l", "--language", help="Force language (auto-detect if not set)")

    # Benchmark
    bench_parser = subparsers.add_parser("benchmark", help="Run performance benchmark")
    bench_parser.add_argument("input", help="Audio file to benchmark with")
    bench_parser.add_argument("--workers", type=int, default=4, help="Max workers to test")

    args = parser.parse_args()

    if args.command == "file":
        transcriber = BatchTranscriber(num_workers=1)
        result = transcriber.transcribe_file(args.input, interaction_id="manual", language=args.language)
        print(f"\nLanguage: {result.detected_language} ({result.language_confidence:.1%})")
        print(f"Duration: {result.duration_seconds:.1f}s")
        print(f"Speed: {result.duration_seconds/result.processing_time:.1f}x real-time")
        print(f"\nTranscript:\n{result.transcript_text}")

    elif args.command == "benchmark":
        print("=" * 60)
        print("PERFORMANCE BENCHMARK")
        print("=" * 60)

        for workers in range(1, args.workers + 1):
            print(f"\n--- Testing with {workers} worker(s) ---")
            transcriber = BatchTranscriber(num_workers=workers)
            files = [
                {"audio_path": args.input, "interaction_id": f"bench_{i}"}
                for i in range(workers * 2)
            ]
            start = time.time()
            results = transcriber.transcribe_batch(files)
            total_time = time.time() - start
            total_audio = sum(r.duration_seconds for r in results if r.success)
            print(f"Workers: {workers} | Files: {len(files)} | "
                  f"Total audio: {total_audio:.0f}s | "
                  f"Wall time: {total_time:.1f}s | "
                  f"Throughput: {total_audio/total_time:.1f}x RT")
    else:
        parser.print_help()
