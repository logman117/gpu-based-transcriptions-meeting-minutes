"""
Voice-Based Sentiment Analysis using Wav2Vec2.

Analyzes emotions from audio recordings using speech emotion recognition.
Optimized for NVIDIA GPUs with batched inference, fp16, and CUDA.

Emotions detected:
- angry, happy, sad, neutral, fearful, disgusted, surprised

Output includes:
- Primary emotion label
- Confidence score
- All emotion probabilities
- Arousal (energy/intensity) estimate
- Valence (positive/negative) estimate
"""

import os
import sys
import json
import time
import argparse
import warnings
from pathlib import Path
from datetime import datetime
from typing import List, Dict, Optional
from dataclasses import dataclass
import threading

import torch
import torch.nn.functional as F
import librosa
import numpy as np
from transformers import (
    AutoModelForAudioClassification,
    AutoFeatureExtractor
)

warnings.filterwarnings("ignore")


@dataclass
class VoiceSentimentResult:
    """Result from voice sentiment analysis."""
    interaction_id: str
    primary_emotion: str
    confidence: float
    all_emotions: Dict[str, float]
    arousal: float  # 0-1, energy/intensity
    valence: float  # 0-1, negative to positive
    error: Optional[str] = None


class VoiceSentimentAnalyzer:
    """
    GPU-accelerated voice sentiment analyzer using Wav2Vec2.

    - Uses fp16 for 2x memory efficiency and faster inference
    - Batched processing to maximize GPU utilization
    - Pre-allocated tensors to reduce memory fragmentation
    """

    # Emotion to valence/arousal mapping (approximate)
    EMOTION_MAPPING = {
        "angry": {"valence": 0.1, "arousal": 0.9},
        "happy": {"valence": 0.9, "arousal": 0.7},
        "sad": {"valence": 0.2, "arousal": 0.3},
        "neutral": {"valence": 0.5, "arousal": 0.5},
        "fearful": {"valence": 0.2, "arousal": 0.8},
        "fear": {"valence": 0.2, "arousal": 0.8},
        "disgusted": {"valence": 0.1, "arousal": 0.6},
        "disgust": {"valence": 0.1, "arousal": 0.6},
        "surprised": {"valence": 0.6, "arousal": 0.8},
        "surprise": {"valence": 0.6, "arousal": 0.8},
        "calm": {"valence": 0.6, "arousal": 0.3},
        "ps": {"valence": 0.6, "arousal": 0.8},
    }

    def __init__(
        self,
        model_name: str = "superb/wav2vec2-base-superb-er",
        device: str = "cuda",
        use_fp16: bool = True,
        max_audio_length: int = 30,
        sample_rate: int = 16000
    ):
        """
        Initialize the voice sentiment analyzer.

        Args:
            model_name: HuggingFace model for emotion recognition
            device: Device to use (cuda/cpu)
            use_fp16: Use half precision for faster inference
            max_audio_length: Maximum audio length to process (seconds)
            sample_rate: Target sample rate for audio
        """
        self.device = device
        self.use_fp16 = use_fp16 and device == "cuda"
        self.max_audio_length = max_audio_length
        self.sample_rate = sample_rate
        self.max_samples = max_audio_length * sample_rate

        print(f"Loading model: {model_name}")
        print(f"Device: {device}, FP16: {self.use_fp16}")

        self.feature_extractor = AutoFeatureExtractor.from_pretrained(model_name)
        self.model = AutoModelForAudioClassification.from_pretrained(model_name)

        self.model = self.model.to(device)
        if self.use_fp16:
            self.model = self.model.half()
        self.model.eval()

        self.id2label = self.model.config.id2label
        print(f"Emotion labels: {list(self.id2label.values())}")

        self.stats = {
            "total": 0, "success": 0, "errors": 0, "total_audio_seconds": 0
        }
        self._stats_lock = threading.Lock()
        self._warmup()

    def _warmup(self):
        """Warmup the model with a dummy input."""
        print("Warming up model...")
        dummy = torch.randn(1, self.sample_rate * 3).to(self.device)
        if self.use_fp16:
            dummy = dummy.half()
        with torch.no_grad():
            with torch.cuda.amp.autocast(enabled=self.use_fp16):
                _ = self.model(dummy)
        if self.device == "cuda":
            torch.cuda.synchronize()
        print("Model ready!")

    def load_audio(self, audio_path: str) -> Optional[np.ndarray]:
        """Load and preprocess audio file using librosa."""
        try:
            waveform, _ = librosa.load(audio_path, sr=self.sample_rate, mono=True)
            if len(waveform) > self.max_samples:
                start = (len(waveform) - self.max_samples) // 2
                waveform = waveform[start:start + self.max_samples]
            return waveform
        except Exception:
            return None

    def analyze_single(self, audio_path: str, interaction_id: str) -> VoiceSentimentResult:
        """Analyze a single audio file."""
        result = VoiceSentimentResult(
            interaction_id=interaction_id,
            primary_emotion="neutral",
            confidence=0.0,
            all_emotions={},
            arousal=0.5,
            valence=0.5
        )

        waveform = self.load_audio(audio_path)
        if waveform is None:
            result.error = "Failed to load audio"
            with self._stats_lock:
                self.stats["total"] += 1
                self.stats["errors"] += 1
            return result

        audio_seconds = len(waveform) / self.sample_rate

        try:
            inputs = self.feature_extractor(
                waveform, sampling_rate=self.sample_rate,
                return_tensors="pt", padding=True
            )
            input_values = inputs.input_values.to(self.device)
            if self.use_fp16:
                input_values = input_values.half()

            with torch.no_grad():
                with torch.cuda.amp.autocast(enabled=self.use_fp16):
                    outputs = self.model(input_values)

            probs = F.softmax(outputs.logits, dim=-1)[0].cpu().float().numpy()
            emotions = {self.id2label[i]: float(probs[i]) for i in range(len(probs))}

            primary_idx = probs.argmax()
            primary_emotion = self.id2label[primary_idx]
            confidence = float(probs[primary_idx])

            arousal = 0.0
            valence = 0.0
            for emotion, prob in emotions.items():
                mapping = self.EMOTION_MAPPING.get(emotion.lower(), {"arousal": 0.5, "valence": 0.5})
                arousal += prob * mapping["arousal"]
                valence += prob * mapping["valence"]

            result.primary_emotion = primary_emotion
            result.confidence = confidence
            result.all_emotions = emotions
            result.arousal = arousal
            result.valence = valence

            with self._stats_lock:
                self.stats["total"] += 1
                self.stats["success"] += 1
                self.stats["total_audio_seconds"] += audio_seconds

        except Exception as e:
            result.error = str(e)[:100]
            with self._stats_lock:
                self.stats["total"] += 1
                self.stats["errors"] += 1

        return result

    def analyze_batch(
        self,
        audio_paths: List[str],
        interaction_ids: List[str],
        batch_size: int = 8
    ) -> List[VoiceSentimentResult]:
        """Analyze a batch of audio files with batched GPU inference."""
        results = []

        for i in range(0, len(audio_paths), batch_size):
            batch_paths = audio_paths[i:i + batch_size]
            batch_ids = interaction_ids[i:i + batch_size]

            waveforms = []
            valid_indices = []

            for j, (path, iid) in enumerate(zip(batch_paths, batch_ids)):
                waveform = self.load_audio(path)
                if waveform is not None and len(waveform) > 1000:
                    waveforms.append(waveform)
                    valid_indices.append(j)
                else:
                    results.append(VoiceSentimentResult(
                        interaction_id=iid, primary_emotion="neutral",
                        confidence=0.0, all_emotions={}, arousal=0.5, valence=0.5,
                        error="Audio too short or failed to load"
                    ))

            if not waveforms:
                continue

            try:
                inputs = self.feature_extractor(
                    waveforms, sampling_rate=self.sample_rate,
                    return_tensors="pt", padding=True
                )
                input_values = inputs.input_values.to(self.device)
                if self.use_fp16:
                    input_values = input_values.half()

                with torch.no_grad():
                    with torch.cuda.amp.autocast(enabled=self.use_fp16):
                        outputs = self.model(input_values)

                all_probs = F.softmax(outputs.logits, dim=-1).cpu().float().numpy()

                for j, probs in enumerate(all_probs):
                    orig_idx = valid_indices[j]
                    iid = batch_ids[orig_idx]

                    emotions = {self.id2label[k]: float(probs[k]) for k in range(len(probs))}
                    primary_idx = probs.argmax()

                    arousal = sum(
                        prob * self.EMOTION_MAPPING.get(em.lower(), {"arousal": 0.5})["arousal"]
                        for em, prob in emotions.items()
                    )
                    valence = sum(
                        prob * self.EMOTION_MAPPING.get(em.lower(), {"valence": 0.5})["valence"]
                        for em, prob in emotions.items()
                    )

                    results.append(VoiceSentimentResult(
                        interaction_id=iid,
                        primary_emotion=self.id2label[primary_idx],
                        confidence=float(probs[primary_idx]),
                        all_emotions=emotions,
                        arousal=arousal,
                        valence=valence
                    ))

                    with self._stats_lock:
                        self.stats["total"] += 1
                        self.stats["success"] += 1
                        self.stats["total_audio_seconds"] += len(waveforms[j]) / self.sample_rate

            except Exception as e:
                for j in valid_indices:
                    results.append(VoiceSentimentResult(
                        interaction_id=batch_ids[j], primary_emotion="neutral",
                        confidence=0.0, all_emotions={}, arousal=0.5, valence=0.5,
                        error=f"Batch error: {str(e)[:50]}"
                    ))

        return results

    def print_stats(self):
        """Print analysis statistics."""
        print("\n" + "=" * 60)
        print("VOICE SENTIMENT ANALYSIS STATISTICS")
        print("=" * 60)
        print(f"Total processed:     {self.stats['total']}")
        print(f"Successful:          {self.stats['success']}")
        print(f"Errors:              {self.stats['errors']}")
        print(f"Total audio:         {self.stats['total_audio_seconds']/60:.1f} minutes")
        if self.stats['total'] > 0:
            print(f"Success rate:        {self.stats['success'] / self.stats['total'] * 100:.1f}%")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Voice sentiment analysis using Wav2Vec2")
    parser.add_argument("audio", help="Path to audio file")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--max-audio-length", type=int, default=30)

    args = parser.parse_args()

    analyzer = VoiceSentimentAnalyzer(
        device="cuda" if torch.cuda.is_available() else "cpu",
        use_fp16=True,
        max_audio_length=args.max_audio_length
    )

    result = analyzer.analyze_single(args.audio, "cli")

    if result.error:
        print(f"Error: {result.error}")
    else:
        print(f"\nPrimary emotion: {result.primary_emotion} ({result.confidence:.1%})")
        print(f"Arousal: {result.arousal:.3f} (0=calm, 1=intense)")
        print(f"Valence: {result.valence:.3f} (0=negative, 1=positive)")
        print(f"\nAll emotions:")
        for emotion, prob in sorted(result.all_emotions.items(), key=lambda x: -x[1]):
            bar = "#" * int(prob * 40)
            print(f"  {emotion:12} {prob:6.1%} {bar}")
