"""Central configuration. Every value can be overridden with an environment variable."""
import os
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

BASE_DIR = Path(__file__).resolve().parent.parent
STATIC_DIR = BASE_DIR / "static"
NOTES_DIR = Path(os.getenv("NOTES_DIR", BASE_DIR / "data" / "notes"))


def _csv(name: str, default: str) -> list[str]:
    return [item.strip() for item in os.getenv(name, default).split(",") if item.strip()]


# --- Model provider (Groq: hosted Whisper + open LLMs). Keep the key in an env var, never in Git.
GROQ_API_KEY = os.getenv("GROQ_API_KEY", "")

# The two configurations we compare in the evaluation. Model names change over time, so
# check https://console.groq.com/docs/models and override via env vars if one is retired.
ASR_MODELS = _csv("ASR_MODELS", "whisper-large-v3-turbo,whisper-large-v3")
LLM_MODELS = _csv("LLM_MODELS", "openai/gpt-oss-20b,openai/gpt-oss-120b")
# Optional spoken-language hint for Whisper (e.g. "en", "hi"). Empty = let Whisper auto-detect.
ASR_LANGUAGE = os.getenv("ASR_LANGUAGE", "").strip() or None
DEFAULT_ASR_MODEL = os.getenv("DEFAULT_ASR_MODEL", ASR_MODELS[0])
DEFAULT_LLM_MODEL = os.getenv("DEFAULT_LLM_MODEL", LLM_MODELS[0])

# --- Input limits (validation) ---
MAX_AUDIO_BYTES = int(float(os.getenv("MAX_AUDIO_MB", "5")) * 1024 * 1024)
MAX_UPLOAD_BYTES = int(float(os.getenv("MAX_UPLOAD_MB", "5")) * 1024 * 1024)
MAX_QUESTION_CHARS = 1000
MAX_HISTORY_TURNS = 6
ALLOWED_NOTE_EXTENSIONS = {".txt", ".md", ".pdf"}

# --- Retrieval (RAG over the student's notes) ---
CHUNK_WORDS = int(os.getenv("CHUNK_WORDS", "120"))
CHUNK_OVERLAP = int(os.getenv("CHUNK_OVERLAP", "30"))
TOP_K = int(os.getenv("TOP_K", "3"))
# Cosine-similarity cut-off below which a chunk is treated as "not relevant".
RELEVANCE_THRESHOLD = float(os.getenv("RELEVANCE_THRESHOLD", "0.08"))

# --- LLM generation ---
# gpt-oss models "think" before answering and those hidden tokens count against the limit, so keep it generous.
LLM_MAX_TOKENS = int(os.getenv("LLM_MAX_TOKENS", "600"))
LLM_REASONING_EFFORT = os.getenv("LLM_REASONING_EFFORT", "low")  # low | medium | high (gpt-oss models only)

# --- Text-to-speech ---
# "gtts"    = server-side Google TTS (MP3). Slower (a network call) but works in every browser.
# "browser" = the server skips TTS and the browser's built-in voice speaks the answer (no server delay).
TTS_ENGINES = ["gtts", "browser"]
DEFAULT_TTS_ENGINE = os.getenv("DEFAULT_TTS_ENGINE", "gtts")
TTS_LANG = os.getenv("TTS_LANG", "en")
TTS_MAX_CHARS = 800
