"""
Step 2: Send transcripts to Claude for structured meeting analysis.

Takes transcript files from step1 and generates professional meeting notes
with action items organized by person, decisions made, and key outcomes.

Supports combining audio transcripts with hand-typed notes for
maximum coverage.

Usage:
    python step2_analyze.py

Requires CLAUDE_ENDPOINT, CLAUDE_DEPLOYMENT, CLAUDE_API_KEY in environment or .env file.
"""
import os
import sys
import json
import time
import re
import requests
from pathlib import Path
from datetime import datetime
from dotenv import load_dotenv

os.environ["PYTHONUNBUFFERED"] = "1"

def log(msg=""):
    print(msg, flush=True)

SCRIPT_DIR = Path(__file__).resolve().parent

# Load env - check multiple possible locations
for env_path in [SCRIPT_DIR / ".env", SCRIPT_DIR.parent.parent / ".env"]:
    if env_path.exists():
        load_dotenv(env_path)
        break

ENDPOINT = os.getenv("CLAUDE_ENDPOINT", "").strip('"')
DEPLOYMENT = os.getenv("CLAUDE_DEPLOYMENT", "").strip('"')
API_KEY = os.getenv("CLAUDE_API_KEY", "").strip('"')


def call_claude(prompt: str) -> str:
    """Send prompt to Claude and return response text."""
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
            log(f"  Claude response: {elapsed:.1f}s, {len(result):,} chars")
            return result
        except Exception as e:
            log(f"  Attempt {attempt+1} failed: {e}")
            if attempt < 2:
                time.sleep(5)
    return ""


def process_meeting(transcript_file: str, meeting_name: str, extra_notes: str = "", extra_context: str = ""):
    """Process a single meeting transcript into structured notes."""
    log(f"\n{'='*60}")
    log(f"  {meeting_name}")
    log(f"{'='*60}")

    transcript_path = SCRIPT_DIR / transcript_file
    if not transcript_path.exists():
        log(f"ERROR: Transcript not found: {transcript_path}")
        return

    transcript = transcript_path.read_text(encoding="utf-8")
    log(f"Transcript: {len(transcript):,} chars")

    notes_section = ""
    if extra_notes:
        notes_section = f"""
---

Here are additional typed notes from the same meeting:

{extra_notes}

---
"""

    prompt = f"""You are analyzing a meeting recording transcript.
{extra_context}

Here is the transcript:

{transcript}
{notes_section}
Produce comprehensive meeting notes in markdown format with ALL of the following sections:

## Meeting Overview
Brief description of what the meeting covered, key participants, and overall purpose.

## Key Discussion Points
Summarize each major topic discussed using subheadings. Include relevant details and positions.

## Decisions Made
List concrete decisions that were agreed upon.

## Key Outcomes
What was accomplished or concluded.

## Action Items & Next Steps (By Person)
List EVERY action item organized by the person responsible:

### [Person Name/Role]
- [ ] Action item (deadline if mentioned)

Be exhaustive. If unclear who owns it, list under "Unassigned".

## Open Questions & Items Needing Follow-Up
Unresolved issues and pending decisions.

## Timeline & Key Dates
Any dates, deadlines, or scheduling items mentioned.

Guidelines:
- Use actual names mentioned in the conversation
- Be thorough but concise
- Prioritize actionability"""

    log("Sending to Claude...")
    analysis = call_claude(prompt)
    if not analysis:
        log("ERROR: No analysis returned")
        return

    # Estimate duration from timestamps
    timestamps = re.findall(r"\[(\d+\.?\d*)s", transcript)
    duration = float(timestamps[-1]) if timestamps else 0

    output_path = SCRIPT_DIR / f"{meeting_name}_notes.md"
    with open(output_path, "w", encoding="utf-8") as f:
        f.write(f"# {meeting_name.replace('_', ' ')} - Meeting Notes\n")
        f.write(f"**Date Generated:** {datetime.now().strftime('%B %d, %Y')}\n")
        f.write(f"**Recording Duration:** {duration/60:.0f} minutes\n")
        f.write(f"**Generated:** {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n\n")
        f.write("---\n\n")
        f.write(analysis)
        f.write("\n\n---\n\n")
        f.write("<details>\n<summary>Full Transcript (click to expand)</summary>\n\n")
        f.write("```\n")
        f.write(transcript)
        f.write("\n```\n\n")
        f.write("</details>\n")

    log(f"Saved: {output_path}")


if __name__ == "__main__":
    if not all([ENDPOINT, DEPLOYMENT, API_KEY]):
        log("ERROR: Set CLAUDE_ENDPOINT, CLAUDE_DEPLOYMENT, CLAUDE_API_KEY in .env")
        sys.exit(1)

    # ------ EDIT THIS ------
    # Process your meeting transcripts here
    process_meeting(
        transcript_file="meeting1_transcript.txt",
        meeting_name="Meeting_1",
        extra_context="- This is a team standup meeting"
    )
    # -----------------------

    log(f"\n{'='*60}")
    log("  ALL DONE")
    log(f"{'='*60}")
