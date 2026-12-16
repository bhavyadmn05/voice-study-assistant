"""Stage 3 - Text-to-speech (text -> MP3 audio) using gTTS."""
import io
import re

from gtts import gTTS

from . import config


def clean_for_speech(text: str) -> str:
    text = re.sub(r"https?://\S+", "", text)
    text = re.sub(r"[*#_`>~]", "", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text[: config.TTS_MAX_CHARS]


def synthesize(text: str, lang: str | None = None) -> bytes:
    spoken = clean_for_speech(text)
    if not spoken:
        raise ValueError("Nothing to speak.")
    buffer = io.BytesIO()
    gTTS(text=spoken, lang=lang or config.TTS_LANG).write_to_fp(buffer)
    return buffer.getvalue()
