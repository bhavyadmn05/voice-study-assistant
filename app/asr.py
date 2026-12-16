"""Stage 1 - Automatic speech recognition (speech -> text) using Whisper."""
from . import config
from .groq_client import get_client


def transcribe(audio_bytes: bytes, filename: str, model: str, language: str | None = None) -> str:
    """Transcribe an audio clip. Groq accepts webm, ogg, mp3, m4a, wav, flac, so no ffmpeg is needed."""
    kwargs = {
        "file": (filename, audio_bytes),
        "model": model,
        "response_format": "json",
        "temperature": 0.0,
    }
    language = language or config.ASR_LANGUAGE
    if language:
        kwargs["language"] = language
    result = get_client().audio.transcriptions.create(**kwargs)
    return (result.text or "").strip()
