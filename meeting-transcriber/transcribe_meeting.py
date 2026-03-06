"""
Meeting Transcriber & AI Note Generator

Transcribes a recorded meeting using faster-whisper with BatchedInferencePipeline
(GPU-accelerated, ~200x real-time on RTX 5090) and sends the transcript to
Claude Opus 4.5 to generate structured meeting notes with outcomes, action
items, and next steps.

Uses distil-large-v3 by default (English-optimized, fastest). Use --model
large-v3 for multilingual recordings.

Usage:
    python transcribe_meeting.py "path/to/recording.m4a"
    python transcribe_meeting.py "path/to/recording.m4a" --attendees "Alice, Bob, Carol, Dave"
    python transcribe_meeting.py "path/to/recording.m4a" --context "Weekly AI standup"
    python transcribe_meeting.py "path/to/recording.m4a" --model large-v3 --language fr
    python transcribe_meeting.py "path/to/recording.m4a" --skip-transcribe --transcript "path/to/existing_transcript.txt"

Supported formats: m4a, mp3, wav, mp4, webm, flac, ogg, wma
Output: Markdown file in ./output/ with timestamped filename
"""

import os
import sys
import json
import time
import argparse
import requests
import re
from pathlib import Path
from datetime import datetime
from dotenv import load_dotenv

# Force unbuffered output so progress shows in real-time
os.environ["PYTHONUNBUFFERED"] = "1"


def log(msg: str = ""):
    """Print with immediate flush."""
    print(msg, flush=True)

# Load .env from same directory as this script
SCRIPT_DIR = Path(__file__).resolve().parent
ENV_PATH = SCRIPT_DIR / ".env"
if ENV_PATH.exists():
    load_dotenv(ENV_PATH)
else:
    log(f"Warning: No .env file found at {ENV_PATH}")
    log("Create one with CLAUDE_ENDPOINT, CLAUDE_DEPLOYMENT, and CLAUDE_API_KEY")

ENDPOINT = os.getenv("CLAUDE_ENDPOINT", "").strip('"')
DEPLOYMENT = os.getenv("CLAUDE_DEPLOYMENT", "").strip('"')
API_KEY = os.getenv("CLAUDE_API_KEY", "").strip('"')

OUTPUT_DIR = SCRIPT_DIR / "output"
OUTPUT_DIR.mkdir(exist_ok=True)


def transcribe_audio(audio_path: str, model_size: str = "distil-large-v3", language: str = None) -> tuple:
    """Transcribe audio file using faster-whisper on GPU with BatchedInferencePipeline."""
    import torch
    from faster_whisper import WhisperModel, BatchedInferencePipeline

    device = "cuda" if torch.cuda.is_available() else "cpu"
    compute_type = "float16" if device == "cuda" else "int8"
    gpu_name = torch.cuda.get_device_name(0) if device == "cuda" else "CPU"

    log(f"Device: {gpu_name}")
    log(f"Loading Whisper model ({model_size}) on {device}...")
    model = WhisperModel(model_size, device=device, compute_type=compute_type)

    # Use BatchedInferencePipeline for massive speedup on long audio
    log("Creating BatchedInferencePipeline...")
    batched = BatchedInferencePipeline(model=model)

    log(f"Transcribing: {audio_path}")
    start = time.time()

    kwargs = {
        "batch_size": 16,
        "vad_filter": True,
        "vad_parameters": {"min_silence_duration_ms": 500},
        "chunk_length": 25,
    }
    if language:
        kwargs["language"] = language

    segments, info = batched.transcribe(audio_path, **kwargs)

    log(f"Detected language: {info.language} (confidence: {info.language_probability:.2f})")
    log(f"Duration: {info.duration:.0f}s ({info.duration/60:.1f} min)")

    lines = []
    for seg in segments:
        ts = f"[{seg.start:.1f}s - {seg.end:.1f}s]"
        text = seg.text.strip()
        lines.append(f"{ts} {text}")

    elapsed = time.time() - start
    speed = info.duration / elapsed if elapsed > 0 else 0
    log(f"Transcription complete: {len(lines)} segments in {elapsed:.1f}s ({speed:.0f}x real-time)")

    transcript_with_timestamps = "\n".join(lines)
    duration_seconds = info.duration

    return transcript_with_timestamps, duration_seconds


def analyze_with_claude(transcript: str, attendees: str = None, context: str = None) -> str:
    """Send transcript to Claude Opus 4.5 for meeting analysis."""
    if not all([ENDPOINT, DEPLOYMENT, API_KEY]):
        log("ERROR: Claude API credentials not configured.")
        log("Set CLAUDE_ENDPOINT, CLAUDE_DEPLOYMENT, and CLAUDE_API_KEY in .env")
        sys.exit(1)

    attendees_line = ""
    if attendees:
        attendees_line = f"\nKnown attendees: {attendees}\n"

    context_line = ""
    if context:
        context_line = f"\nMeeting context: {context}\n"

    prompt = f"""You are analyzing a transcript of an internal meeting. Your job is to produce comprehensive, actionable meeting notes.
{attendees_line}{context_line}
Here is the full transcript:

{transcript}

---

Produce a comprehensive meeting summary in markdown format with ALL of the following sections:

## Meeting Overview
Brief description of what the meeting was about, who participated (identify speakers from the conversation if attendees weren't listed), and the overall context.

## Key Discussion Points
Summarize each major topic discussed, in the order they came up. Use subheadings for each topic. Include relevant details and positions different people took.

## Decisions Made
List any concrete decisions that were agreed upon. If no clear decisions were made, note that.

## Key Outcomes
What was accomplished or concluded in this meeting.

## Action Items & Next Steps
List EVERY specific action item with:
- [ ] **Person responsible**: What they need to do (deadline if mentioned)
Format as a checklist. Be thorough - capture every commitment made, even small ones.

## Open Questions & Blockers
List unresolved issues, dependencies, or blockers that were identified. Note who needs to resolve each one.

## Strategic Insights
Any important observations about project direction, risks, organizational dynamics, or opportunities that came up in the discussion.

Guidelines:
- Use the actual names of people mentioned in the conversation
- Be thorough but concise - capture nuance without being verbose
- If the conversation shifts to a sidebar or different topic, note the transition
- Flag any disagreements or tensions constructively
- Prioritize actionability - someone reading this should know exactly what to do next"""

    log("Sending transcript to Claude for analysis...")
    headers = {
        "Content-Type": "application/json",
        "x-api-key": API_KEY,
        "anthropic-version": "2023-06-01",
    }
    payload = {
        "model": DEPLOYMENT,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": 8000,
        "temperature": 0,
    }
    url = f"{ENDPOINT.rstrip('/')}/v1/messages"

    for attempt in range(3):
        try:
            start = time.time()
            resp = requests.post(url, headers=headers, json=payload, timeout=300)
            elapsed = time.time() - start

            if resp.status_code == 429:
                wait = float(resp.headers.get("Retry-After", 30))
                log(f"  Rate limited, waiting {wait}s...")
                time.sleep(wait)
                continue

            resp.raise_for_status()
            data = resp.json()

            if "content" in data and isinstance(data["content"], list):
                result = data["content"][0].get("text", "")
            else:
                result = json.dumps(data, indent=2)

            log(f"Analysis complete in {elapsed:.1f}s ({len(result):,} chars)")
            return result

        except Exception as e:
            log(f"  Attempt {attempt + 1} failed: {e}")
            if attempt < 2:
                time.sleep(5)

    log("ERROR: Failed to get response from Claude after 3 attempts")
    sys.exit(1)


def generate_output(
    audio_path: str,
    analysis: str,
    transcript: str,
    duration_seconds: float,
) -> Path:
    """Write the final markdown file."""
    audio_name = Path(audio_path).stem
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    safe_name = re.sub(r"[^\w\s-]", "", audio_name).strip().replace(" ", "_")
    output_filename = f"{safe_name}_{timestamp}.md"
    output_path = OUTPUT_DIR / output_filename

    duration_min = duration_seconds / 60
    date_str = datetime.now().strftime("%B %d, %Y")

    with open(output_path, "w", encoding="utf-8") as f:
        f.write(f"# Meeting Notes: {audio_name}\n")
        f.write(f"**Date:** {date_str}\n")
        f.write(f"**Recording:** {Path(audio_path).name}\n")
        f.write(f"**Duration:** {duration_min:.0f} minutes\n")
        f.write(f"**Generated:** {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n\n")
        f.write("---\n\n")
        f.write(analysis)
        f.write("\n\n---\n\n")
        f.write("<details>\n<summary>Full Transcript (click to expand)</summary>\n\n")
        f.write("```\n")
        f.write(transcript)
        f.write("\n```\n\n")
        f.write("</details>\n")

    # Also save raw transcript as separate file
    transcript_path = OUTPUT_DIR / f"{safe_name}_{timestamp}_transcript.txt"
    with open(transcript_path, "w", encoding="utf-8") as f:
        f.write(transcript)

    log(f"\nOutput saved:")
    log(f"  Meeting notes: {output_path}")
    log(f"  Raw transcript: {transcript_path}")

    return output_path


def main():
    parser = argparse.ArgumentParser(
        description="Transcribe a meeting recording and generate AI-powered meeting notes.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python transcribe_meeting.py "recording.m4a"
  python transcribe_meeting.py meeting.mp3 --attendees "Alice, Bob, Carol"
  python transcribe_meeting.py call.wav --context "Q1 planning review" --model medium
  python transcribe_meeting.py foreign.m4a --model large-v3 --language fr
  python transcribe_meeting.py --skip-transcribe --transcript notes.txt
        """,
    )
    parser.add_argument("audio", nargs="?", help="Path to audio/video file")
    parser.add_argument("--attendees", "-a", help="Comma-separated list of attendees")
    parser.add_argument("--context", "-c", help="Brief meeting context/purpose")
    parser.add_argument("--model", "-m", default="distil-large-v3",
                        choices=["tiny", "base", "small", "medium", "large-v3", "distil-large-v3"],
                        help="Whisper model size (default: distil-large-v3, fastest for English)")
    parser.add_argument("--language", "-l", help="Language code (default: auto-detect)")
    parser.add_argument("--skip-transcribe", action="store_true",
                        help="Skip transcription, use existing transcript file")
    parser.add_argument("--transcript", "-t", help="Path to existing transcript file (use with --skip-transcribe)")

    args = parser.parse_args()

    if not args.skip_transcribe and not args.audio:
        parser.error("Audio file path is required (or use --skip-transcribe --transcript)")

    if args.skip_transcribe and not args.transcript:
        parser.error("--transcript is required when using --skip-transcribe")

    log("=" * 60)
    log("  MEETING TRANSCRIBER & NOTE GENERATOR")
    log("=" * 60)
    log()

    # Step 1: Transcribe
    if args.skip_transcribe:
        log(f"Loading existing transcript: {args.transcript}")
        with open(args.transcript, "r", encoding="utf-8") as f:
            transcript = f.read()
        duration = 0
        audio_path = args.transcript
        # Try to estimate duration from timestamps
        timestamps = re.findall(r"\[(\d+\.?\d*)s", transcript)
        if timestamps:
            duration = float(timestamps[-1])
    else:
        audio_path = args.audio
        if not Path(audio_path).exists():
            log(f"ERROR: File not found: {audio_path}")
            sys.exit(1)

        log(f"Audio file: {audio_path}")
        log(f"Model: {args.model}")
        log(f"Language: {args.language or 'auto-detect'}")
        log()

        transcript, duration = transcribe_audio(
            audio_path,
            model_size=args.model,
            language=args.language,
        )

    log()

    # Step 2: Analyze with Claude
    analysis = analyze_with_claude(transcript, args.attendees, args.context)

    # Step 3: Generate output
    output_path = generate_output(audio_path, analysis, transcript, duration)

    log()
    log("=" * 60)
    log("  DONE")
    log("=" * 60)

    return output_path


if __name__ == "__main__":
    main()
