"""
Step 1: Fast transcription using BatchedInferencePipeline + distil-large-v3.

Processes long meeting recordings at 200x+ real-time on NVIDIA GPUs.
Outputs timestamped transcript text files.

Usage:
    python step1_transcribe.py

Edit the 'meetings' list below to point to your audio files.
"""
import os
import sys
import time
import torch
from pathlib import Path
from faster_whisper import WhisperModel, BatchedInferencePipeline

os.environ["PYTHONUNBUFFERED"] = "1"

def log(msg=""):
    print(msg, flush=True)

SCRIPT_DIR = Path(__file__).resolve().parent

device = "cuda" if torch.cuda.is_available() else "cpu"
compute_type = "float16" if device == "cuda" else "int8"

gpu_name = torch.cuda.get_device_name(0) if device == "cuda" else "CPU"
log(f"Device: {gpu_name}")

# Use distil-large-v3 for English - much faster, same quality
log("Loading distil-large-v3 model...")
model = WhisperModel("distil-large-v3", device=device, compute_type=compute_type)

# Wrap in BatchedInferencePipeline for massive speedup on long audio
log("Creating BatchedInferencePipeline...")
batched = BatchedInferencePipeline(model=model)
log("Ready.\n")

# ------ EDIT THIS LIST ------
# Add your meeting audio files here
meetings = [
    "meeting1.m4a",
    "meeting2.m4a",
]
# ----------------------------

for audio_file in meetings:
    audio_path = SCRIPT_DIR / audio_file
    if not audio_path.exists():
        log(f"SKIP: {audio_file} not found")
        continue

    log(f"Transcribing: {audio_file}")
    start = time.time()

    segments, info = batched.transcribe(
        str(audio_path),
        language="en",        # Set to None for auto-detect, or use --model large-v3
        batch_size=16,
        vad_filter=True,
        vad_parameters={"min_silence_duration_ms": 500},
        chunk_length=25,
    )

    log(f"Duration: {info.duration:.0f}s ({info.duration/60:.1f} min)")

    lines = []
    for seg in segments:
        lines.append(f"[{seg.start:.1f}s - {seg.end:.1f}s] {seg.text.strip()}")

    elapsed = time.time() - start
    speed = info.duration / elapsed if elapsed > 0 else 0
    log(f"Done: {len(lines)} segments in {elapsed:.1f}s ({speed:.1f}x real-time)")

    # Save transcript
    stem = audio_path.stem.replace(" ", "_")
    out_path = SCRIPT_DIR / f"{stem}_transcript.txt"
    with open(out_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    log(f"Saved: {out_path}\n")

log("All transcriptions complete!")
