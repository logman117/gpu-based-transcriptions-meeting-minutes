# CX-AI Voice & Meeting Intelligence Toolkit

A production-grade toolkit for **GPU-accelerated audio transcription**, **AI-powered meeting minutes generation**, **multi-language detection & routing**, and **voice emotion analysis** -- built for processing hours-long recordings at 200x+ real-time speed.

## What's In Here

| Module | What It Does | Key Tech |
|--------|-------------|----------|
| [meeting-transcriber/](meeting-transcriber/) | Drop in a recording, get structured meeting notes | faster-whisper + Claude |
| [transcription/](transcription/) | GPU-optimized transcription engines with smart language routing | faster-whisper, BatchedInferencePipeline, CUDA |
| [voice-sentiment/](voice-sentiment/) | Detect emotions (angry, happy, sad, etc.) from audio tone | Wav2Vec2, PyTorch |
| [ai-enrichment/](ai-enrichment/) | Extract summaries, intent, sentiment, entities from transcripts | Claude Opus 4.5 |
| [speech-to-text/](speech-to-text/) | Azure Speech-to-Text with 10-language auto-detection | Azure Cognitive Services |
| [examples/](examples/) | Real-world meeting processing pipeline (83+ minute recordings) | All of the above |

---

## Highlights

### Transcribe Hours-Long Files in Seconds

Using `BatchedInferencePipeline` from faster-whisper with CUDA acceleration, we process audio at **200x+ real-time speed** on an NVIDIA RTX 5090:

- **83 minutes of audio** transcribed in **~24 seconds**
- VAD (Voice Activity Detection) skips silence automatically
- 25-second chunk processing with batch_size=16

```python
from faster_whisper import WhisperModel, BatchedInferencePipeline

model = WhisperModel("distil-large-v3", device="cuda", compute_type="float16")
batched = BatchedInferencePipeline(model=model)

segments, info = batched.transcribe(
    "meeting.m4a",
    batch_size=16,
    vad_filter=True,
    vad_parameters={"min_silence_duration_ms": 500},
    chunk_length=25,
)
```

### Smart Language Detection & Routing

The system uses a **two-stage pipeline** to handle multilingual audio efficiently:

```
Stage 1: Fast language detection (Whisper tiny model, ~0.1s)
Stage 2: Route to optimal model based on detected language
   - English detected --> distil-large-v3 (faster, English-optimized)
   - Other language   --> large-v3 (best multilingual accuracy)
```

**10 languages supported** in the Azure Speech pipeline:
English, French, German, Dutch, Spanish, Italian, Polish, Swedish, Danish, Hungarian

**Whisper pipeline** supports 99+ languages via large-v3 with automatic detection and confidence scoring:

```
Detected language: en (confidence: 0.98)
Detected language: fr (confidence: 0.95)
Detected language: de (confidence: 0.91)
```

### Recording to Meeting Minutes in One Command

```bash
python transcribe_meeting.py "standup.m4a"
python transcribe_meeting.py "call.mp3" --attendees "Alice, Bob, Carol"
python transcribe_meeting.py "meeting.wav" --model large-v3 --language fr
```

Output is structured markdown with 7 sections:
1. Meeting Overview
2. Key Discussion Points (with subheadings per topic)
3. Decisions Made
4. Key Outcomes
5. Action Items & Next Steps (checklist format with owner + deadline)
6. Open Questions & Blockers
7. Strategic Insights

The transcript is embedded in a collapsible `<details>` section at the bottom.

### Voice Emotion Recognition

Separate from text sentiment -- this analyzes the **audio waveform itself** using Wav2Vec2:

```
Emotions: angry, happy, sad, neutral, fearful, disgusted, surprised
Output:   primary emotion + confidence + arousal (0-1) + valence (0-1)
```

- Uses `superb/wav2vec2-base-superb-er` model
- FP16 inference on CUDA for 2x memory efficiency
- Batched processing (batch_size=16) for maximum GPU utilization
- Outputs both discrete emotion labels AND continuous arousal/valence scores

### AI-Powered Call Analysis

Claude Opus 4.5 extracts structured data from transcripts:

```json
{
  "summary": "Customer called about a malfunctioning motor on their X200 unit...",
  "intent": "technical_support",
  "sentiment": {
    "label": "negative",
    "score": 0.3,
    "customer_emotion": "frustrated",
    "resolution": "resolved"
  },
  "products": ["X200"],
  "parts": ["drive motor assembly"],
  "serial_numbers": ["SN-12345"],
  "order_numbers": []
}
```

- 25 parallel workers with rate limit handling (respects Retry-After headers)
- Exponential backoff on errors
- Batch processing with periodic DB saves

---

## Architecture

```
                     Audio Input (m4a/mp3/wav/flac/ogg/webm/wma)
                                    |
                    +---------------+---------------+
                    |                               |
            [SHORT PATH]                    [LONG PATH >30s]
          Direct transcribe              BatchedInferencePipeline
          (beam_size=5)                  (batch_size=16, chunk=25s)
                    |                               |
                    +---------------+---------------+
                                    |
                        Language Detection (tiny model)
                                    |
                    +---------------+---------------+
                    |                               |
              English detected              Other language detected
              distil-large-v3               large-v3
              (faster)                      (most accurate)
                    |                               |
                    +---------------+---------------+
                                    |
                              Transcript Text
                                    |
                    +-------+-------+-------+
                    |       |       |       |
                 Claude  Voice    Azure   Meeting
                Enrichment Sentiment STT  Minutes
                (intent,  (emotion, (10    (7-section
                summary)  arousal)  langs) markdown)
```

---

## LLMs & Models Used

| Component | Model | Provider | Purpose |
|-----------|-------|----------|---------|
| Fast transcription (English) | `distil-large-v3` | faster-whisper (local) | GPU-accelerated ASR, English-optimized |
| Multilingual transcription | `large-v3` | faster-whisper (local) | 99+ language support |
| Language detection | `tiny` | faster-whisper (local) | ~0.1s language ID |
| Meeting analysis & enrichment | `Claude Opus 4.5` | Anthropic (via Azure AI Foundry) | Structured note generation |
| Voice emotion recognition | `wav2vec2-base-superb-er` | HuggingFace (local) | 7-emotion classification |
| Multi-language STT | Azure Speech Service | Azure Cognitive Services | 10-language auto-detect |

All transcription models run **locally on GPU** -- no audio data leaves your machine. Only the text transcript is sent to Claude for analysis.

---

## Performance Benchmarks

Measured on NVIDIA RTX 5090 (32GB VRAM):

| Audio Length | Transcription Time | Speed | Method |
|-------------|-------------------|-------|--------|
| 83 min | 24s | 207x real-time | BatchedInferencePipeline |
| 85 min | 24s | 210x real-time | BatchedInferencePipeline |
| 5 min | 0.4s | 750x real-time | Direct transcribe |
| 30s | 0.3s | 100x real-time | Direct transcribe |

BatchedInferencePipeline provides **2.8-12.5x speedup** over standard transcription for audio >30 seconds.

---

## Setup

### Prerequisites

- Python 3.10+
- NVIDIA GPU with CUDA support (CPU fallback available but slower)
- FFmpeg (for audio format conversion)

### Install

```bash
pip install -r requirements.txt
```

### Configuration

Copy `.env.example` to `.env` and fill in your API keys:

```bash
cp .env.example .env
```

You need:
- **Claude API key** (for meeting analysis & enrichment) -- via Anthropic or Azure AI Foundry
- **Azure Speech key** (only if using the Azure Speech-to-Text module)

The transcription models (faster-whisper) download automatically from HuggingFace on first run.

---

## Quick Start

### 1. Transcribe a meeting and get notes

```bash
cd meeting-transcriber
python transcribe_meeting.py "path/to/recording.m4a"
```

### 2. Smart transcription with language routing

```python
from transcription.optimized_transcriber import OptimizedTranscriber

transcriber = OptimizedTranscriber(device="cuda", compute_type="float16")
record, duration, time_taken, error = transcriber.transcribe_file("call.mp3", "call-001")

print(f"Language: {record.detected_language}")
print(f"Speed: {duration/time_taken:.0f}x real-time")
print(f"Transcript: {record.transcript_text[:200]}...")
```

### 3. Voice emotion analysis

```python
from voice_sentiment.voice_sentiment_analysis import VoiceSentimentAnalyzer

analyzer = VoiceSentimentAnalyzer(device="cuda", use_fp16=True)
result = analyzer.analyze_single("angry_customer.mp3", "call-001")

print(f"Emotion: {result.primary_emotion} ({result.confidence:.0%})")
print(f"Arousal: {result.arousal:.2f}  Valence: {result.valence:.2f}")
```

---

## Testing

63 tests covering all modules with full mocking of GPU/API dependencies -- runs anywhere, no GPU or API keys needed.

```bash
pip install pytest
python -m pytest tests/ -v
```

**Test coverage by module:**

| Test File | Module | Tests | What's Tested |
|-----------|--------|-------|---------------|
| `test_meeting_transcriber.py` | meeting-transcriber | 9 | Transcription output, Claude API calls, retry logic, markdown generation, CLI parsing |
| `test_transcription.py` | transcription | 14 | Language routing (EN vs multilingual), CPU fallback, model loading, batch threshold, VRAM scaling, stats |
| `test_ai_enrichment.py` | ai-enrichment | 18 | JSON parsing (direct, markdown, surrounded), rate limiting, retries, timeouts, sentiment serialization |
| `test_voice_sentiment.py` | voice-sentiment | 12 | Emotion mapping bounds, arousal/valence values, audio truncation, batch error handling |
| `test_speech_to_text.py` | speech-to-text | 6 | Language list validation (BCP 47 format), API key requirement, config defaults |

All external dependencies (faster-whisper, torch CUDA, Claude API, Azure SDK) are mocked so tests run in ~5 seconds on any machine.

---

## Project Structure

```
.
├── meeting-transcriber/          # One-command meeting-to-notes
│   ├── transcribe_meeting.py     # Main CLI tool
│   ├── requirements.txt
│   └── .env.example
│
├── transcription/                # GPU transcription engines
│   ├── optimized_transcriber.py  # BatchedInferencePipeline (fastest)
│   ├── smart_transcribe.py       # 2-stage language routing
│   ├── batch_transcribe.py       # Parallel GPU workers
│   └── requirements.txt
│
├── voice-sentiment/              # Audio emotion recognition
│   ├── voice_sentiment_analysis.py
│   └── requirements.txt
│
├── ai-enrichment/                # LLM-powered analysis
│   ├── enrich_with_claude.py
│   └── requirements.txt
│
├── speech-to-text/               # Azure multi-language STT
│   ├── speech_to_text.py
│   └── requirements.txt
│
├── tests/                        # 63 unit tests (all mocked, no GPU needed)
│   ├── test_meeting_transcriber.py
│   ├── test_transcription.py
│   ├── test_ai_enrichment.py
│   ├── test_voice_sentiment.py
│   └── test_speech_to_text.py
│
└── examples/
    └── meeting-processing/       # Real-world pipeline example
        ├── step1_transcribe.py   # GPU transcription
        └── step2_analyze.py      # Claude analysis
```

---

## License

MIT
