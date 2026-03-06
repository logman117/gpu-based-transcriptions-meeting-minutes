"""
Azure Speech-to-Text with Automatic Language Detection.

Supports 10 European languages with continuous recognition.
Auto-detects the spoken language and returns the transcript
along with detected language code and confidence score.

Supported languages:
- English (US), French, German, Dutch, Spanish
- Italian, Polish, Swedish, Danish, Hungarian

Requirements:
    pip install azure-cognitiveservices-speech
    Set AZURE_SPEECH_KEY and AZURE_SPEECH_REGION in environment
"""

import os
import threading
import azure.cognitiveservices.speech as speechsdk


# Configuration from environment
AZURE_SPEECH_KEY = os.getenv("AZURE_SPEECH_KEY", "")
AZURE_SPEECH_REGION = os.getenv("AZURE_SPEECH_REGION", "eastus")

# Supported languages for auto-detection
SUPPORTED_LANGUAGES = [
    "en-US",  # English (US)
    "fr-FR",  # French (France)
    "de-DE",  # German (Germany)
    "nl-NL",  # Dutch (Netherlands)
    "es-ES",  # Spanish (Spain)
    "it-IT",  # Italian (Italy)
    "pl-PL",  # Polish (Poland)
    "sv-SE",  # Swedish (Sweden)
    "da-DK",  # Danish (Denmark)
    "hu-HU",  # Hungarian (Hungary)
]


def transcribe(audio_file: str) -> tuple:
    """
    Transcribe WAV file using Azure Speech-to-Text with auto-detect language.

    Args:
        audio_file: Path to WAV audio file (16kHz mono recommended)

    Returns:
        Tuple of (transcript_text, detected_language, language_confidence)

    Example:
        text, lang, conf = transcribe("meeting.wav")
        print(f"Language: {lang}")  # e.g., "en-US"
        print(f"Transcript: {text}")
    """
    if not AZURE_SPEECH_KEY:
        raise ValueError("AZURE_SPEECH_KEY not set. Set it in your environment or .env file.")

    speech_config = speechsdk.SpeechConfig(
        subscription=AZURE_SPEECH_KEY,
        region=AZURE_SPEECH_REGION
    )

    # Enable continuous language detection (required for multi-language audio)
    speech_config.set_property(
        speechsdk.PropertyId.SpeechServiceConnection_LanguageIdMode,
        "Continuous"
    )

    # Configure auto-detection for all supported languages
    auto_detect_config = speechsdk.languageconfig.AutoDetectSourceLanguageConfig(
        languages=SUPPORTED_LANGUAGES
    )

    audio_config = speechsdk.audio.AudioConfig(filename=audio_file)

    recognizer = speechsdk.SpeechRecognizer(
        speech_config=speech_config,
        auto_detect_source_language_config=auto_detect_config,
        audio_config=audio_config
    )

    transcription = []
    detected_language = None
    language_confidence = None
    done = threading.Event()

    def recognized(evt):
        nonlocal detected_language, language_confidence
        if evt.result.reason == speechsdk.ResultReason.RecognizedSpeech:
            transcription.append(evt.result.text)
            if detected_language is None:
                lang_result = speechsdk.AutoDetectSourceLanguageResult(evt.result)
                detected_language = lang_result.language
                language_confidence = lang_result.language_confidence

    def canceled(evt):
        if evt.result.cancellation_details.error_details:
            print("Recognition error:", evt.result.cancellation_details.error_details)
        done.set()

    def session_stopped(evt):
        done.set()

    recognizer.recognized.connect(recognized)
    recognizer.canceled.connect(canceled)
    recognizer.session_stopped.connect(session_stopped)

    print(f"Transcribing with continuous recognition ({len(SUPPORTED_LANGUAGES)} languages)...")
    recognizer.start_continuous_recognition()

    # Wait until audio is fully processed
    done.wait()
    recognizer.stop_continuous_recognition()

    return " ".join(transcription), detected_language, language_confidence


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Azure Speech-to-Text with language detection")
    parser.add_argument("audio", help="Path to WAV audio file")

    args = parser.parse_args()

    text, lang, conf = transcribe(args.audio)
    print(f"\nDetected language: {lang}")
    print(f"Confidence: {conf}")
    print(f"\nTranscript ({len(text)} chars):\n{text}")
