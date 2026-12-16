"""FastAPI backend for the Voice-Based AI Assistant.

Pipeline for a spoken question:
    microphone audio -> [ASR: Whisper] -> text -> [retrieval over notes] -> [LLM] -> answer -> [TTS: gTTS] -> audio
"""
import base64
import json
import logging
import re
import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Literal

import groq
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field, field_validator

from . import asr, config, llm, tts
from .rag import NotesIndex

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("voice-assistant")

index = NotesIndex(config.NOTES_DIR, config.CHUNK_WORDS, config.CHUNK_OVERLAP)

AUDIO_EXTENSIONS = {".webm", ".ogg", ".mp3", ".m4a", ".mp4", ".wav", ".flac", ".mpeg", ".mpga"}


@asynccontextmanager
async def lifespan(_: FastAPI):
    config.NOTES_DIR.mkdir(parents=True, exist_ok=True)
    index.rebuild()
    logger.info("Indexed %d chunks from %s", len(index.chunks), config.NOTES_DIR)
    yield


app = FastAPI(title="Voice-Based AI Assistant", version="1.0.0", lifespan=lifespan)


# ----------------------------------------------------------------------------- helpers
class Turn(BaseModel):
    role: Literal["user", "assistant"]
    content: str

    @field_validator("content")
    @classmethod
    def shorten(cls, value: str) -> str:
        # A long earlier answer must not make the next question fail, so trim it instead of rejecting it.
        return value[: config.MAX_QUESTION_CHARS]


class TextChatRequest(BaseModel):
    message: str = Field(min_length=1, max_length=config.MAX_QUESTION_CHARS)
    history: list[Turn] = []
    llm_model: str | None = None
    use_rag: bool = True
    speak: bool = True
    tts_engine: str | None = None


def ms(start: float) -> int:
    return round((time.perf_counter() - start) * 1000)


def to_http_error(exc: Exception, stage: str) -> HTTPException:
    """Turn provider exceptions into short, user-friendly messages."""
    logger.exception("%s failed", stage)
    if isinstance(exc, groq.RateLimitError):
        return HTTPException(429, "The AI service is busy (rate limit reached). Wait a few seconds and try again.")
    if isinstance(exc, groq.AuthenticationError):
        return HTTPException(500, "The server's API key was rejected. Check GROQ_API_KEY.")
    if isinstance(exc, groq.APIConnectionError):
        return HTTPException(503, f"Could not reach the {stage} service. Check the internet connection and retry.")
    if isinstance(exc, groq.APIError):
        return HTTPException(502, f"The {stage} service returned an error. Try again, or pick another model.")
    if isinstance(exc, RuntimeError):
        return HTTPException(500, str(exc))
    return HTTPException(500, f"Unexpected error during {stage}.")


def parse_history(raw: str) -> list[dict]:
    try:
        data = json.loads(raw or "[]")
        turns = [Turn(**item) for item in data]
    except Exception:
        raise HTTPException(422, "Conversation history was malformed.")
    return [t.model_dump() for t in turns[-config.MAX_HISTORY_TURNS:]]


def check_model(model: str, allowed: list[str], label: str) -> str:
    if model not in allowed:
        raise HTTPException(422, f"Unknown {label} model '{model}'. Choose one of: {', '.join(allowed)}.")
    return model


def answer_question(question: str, history: list[dict], llm_model: str, use_rag: bool, speak: bool, tts_engine: str, timings: dict) -> dict:
    """Stages 2 and 3: retrieval + LLM + TTS. Shared by the voice and text endpoints."""
    chunks: list[dict] = []
    if use_rag:
        t = time.perf_counter()
        chunks = index.search(question, k=config.TOP_K, threshold=config.RELEVANCE_THRESHOLD)
        timings["retrieval_ms"] = ms(t)

    t = time.perf_counter()
    try:
        answer = llm.generate(question, history, llm_model, chunks, use_rag)
    except Exception as exc:
        raise to_http_error(exc, "language model")
    timings["llm_ms"] = ms(t)

    audio_b64, warning = None, None
    # With the "browser" engine the server skips TTS and the page speaks the answer itself.
    if speak and answer and tts_engine == "gtts":
        t = time.perf_counter()
        try:
            audio_b64 = base64.b64encode(tts.synthesize(answer)).decode("ascii")
        except Exception:
            logger.exception("TTS failed")
            warning = "Voice output is unavailable right now, so the answer is shown as text only."
        timings["tts_ms"] = ms(t)

    best: dict[str, dict] = {}
    for c in chunks:
        if c["source"] not in best or c["score"] > best[c["source"]]["score"]:
            best[c["source"]] = {"source": c["source"], "score": c["score"], "snippet": c["text"][:160]}
    return {
        "answer": answer,
        "sources": sorted(best.values(), key=lambda s: -s["score"]),
        "audio_b64": audio_b64,
        "audio_mime": "audio/mpeg",
        "warning": warning,
        "rag_found_context": bool(chunks) if use_rag else None,
        "tts_engine": tts_engine,
    }


def safe_note_name(filename: str) -> str:
    name = re.sub(r"[^A-Za-z0-9._-]", "_", Path(filename or "").name)
    if not name or Path(name).suffix.lower() not in config.ALLOWED_NOTE_EXTENSIONS:
        raise HTTPException(422, "Only .txt, .md and .pdf notes are supported.")
    return name


def note_path(name: str) -> Path:
    path = (config.NOTES_DIR / name).resolve()
    if path.parent != config.NOTES_DIR.resolve():
        raise HTTPException(422, "Invalid file name.")
    return path


# ----------------------------------------------------------------------------- API routes
@app.get("/api/health")
def health():
    """Used by Render's health check and handy in the viva to prove the deployment is alive and configured."""
    return {
        "status": "ok",
        "api_key_configured": bool(config.GROQ_API_KEY),   # never return the key itself
        "notes_indexed": len(index.list_notes()),
        "chunks_indexed": len(index.chunks),
        "asr_model": config.DEFAULT_ASR_MODEL,
        "llm_model": config.DEFAULT_LLM_MODEL,
    }


@app.get("/api/config")
def get_config():
    return {
        "asr_models": config.ASR_MODELS,
        "llm_models": config.LLM_MODELS,
        "default_asr_model": config.DEFAULT_ASR_MODEL,
        "default_llm_model": config.DEFAULT_LLM_MODEL,
        "max_audio_mb": config.MAX_AUDIO_BYTES / 1024 / 1024,
        "tts_engines": config.TTS_ENGINES,
        "default_tts_engine": config.DEFAULT_TTS_ENGINE,
        "api_key_configured": bool(config.GROQ_API_KEY),
    }


@app.post("/api/chat/voice")
def chat_voice(
    audio: UploadFile = File(...),
    asr_model: str = Form(config.DEFAULT_ASR_MODEL),
    llm_model: str = Form(config.DEFAULT_LLM_MODEL),
    use_rag: bool = Form(True),
    speak: bool = Form(True),
    tts_engine: str = Form(config.DEFAULT_TTS_ENGINE),
    history: str = Form("[]"),
):
    check_model(asr_model, config.ASR_MODELS, "speech-recognition")
    check_model(llm_model, config.LLM_MODELS, "language")
    check_model(tts_engine, config.TTS_ENGINES, "voice (TTS)")
    past = parse_history(history)

    filename = audio.filename or "speech.webm"
    looks_like_audio = (audio.content_type or "").startswith(("audio/", "video/webm"))
    if not looks_like_audio and Path(filename).suffix.lower() not in AUDIO_EXTENSIONS:
        raise HTTPException(422, "That file does not look like audio. Record your question with the microphone.")
    data = audio.file.read(config.MAX_AUDIO_BYTES + 1)
    if len(data) > config.MAX_AUDIO_BYTES:
        raise HTTPException(413, f"Recording is too long. Keep it under {config.MAX_AUDIO_BYTES // (1024 * 1024)} MB (about 30 seconds).")
    if len(data) < 1000:
        raise HTTPException(422, "The recording was empty. Hold the microphone button and speak, then try again.")

    timings: dict[str, int] = {}
    started = time.perf_counter()

    t = time.perf_counter()
    try:
        transcript = asr.transcribe(data, filename, asr_model)
    except Exception as exc:
        raise to_http_error(exc, "speech recognition")
    timings["asr_ms"] = ms(t)
    if not transcript:
        raise HTTPException(422, "I could not hear any speech. Move closer to the microphone and try again.")

    result = answer_question(transcript, past, llm_model, use_rag, speak, tts_engine, timings)
    timings["total_ms"] = ms(started)
    return {"transcript": transcript, "timings": timings, "models": {"asr": asr_model, "llm": llm_model}, **result}


@app.post("/api/chat/text")
def chat_text(req: TextChatRequest):
    llm_model = check_model(req.llm_model or config.DEFAULT_LLM_MODEL, config.LLM_MODELS, "language")
    tts_engine = check_model(req.tts_engine or config.DEFAULT_TTS_ENGINE, config.TTS_ENGINES, "voice (TTS)")
    question = req.message.strip()
    if not question:
        raise HTTPException(422, "Please type or say a question.")
    timings: dict[str, int] = {}
    started = time.perf_counter()
    # Keep only the most recent turns, exactly like the voice endpoint, so the prompt cannot grow without limit.
    past = [t.model_dump() for t in req.history[-config.MAX_HISTORY_TURNS:]]
    result = answer_question(question, past, llm_model, req.use_rag, req.speak, tts_engine, timings)
    timings["total_ms"] = ms(started)
    return {"transcript": question, "timings": timings, "models": {"asr": None, "llm": llm_model}, **result}


@app.get("/api/notes")
def list_notes():
    return {"notes": index.list_notes(), "total_chunks": len(index.chunks)}


@app.post("/api/notes")
def upload_note(file: UploadFile = File(...)):
    name = safe_note_name(file.filename)
    data = file.file.read(config.MAX_UPLOAD_BYTES + 1)
    if len(data) > config.MAX_UPLOAD_BYTES:
        raise HTTPException(413, f"File is too large (limit {config.MAX_UPLOAD_BYTES // (1024 * 1024)} MB).")
    if not data:
        raise HTTPException(422, "The file is empty.")
    config.NOTES_DIR.mkdir(parents=True, exist_ok=True)
    path = note_path(name)
    previous = path.read_bytes() if path.exists() else None   # kept in case the new file is unreadable
    path.write_bytes(data)
    index.rebuild()
    if name not in {n["name"] for n in index.list_notes()}:
        if previous is None:
            path.unlink(missing_ok=True)
        else:
            path.write_bytes(previous)
        index.rebuild()
        raise HTTPException(422, "No readable text was found in that file (scanned PDFs are not supported).")
    return {"uploaded": name, "notes": index.list_notes()}


@app.delete("/api/notes/{name}")
def delete_note(name: str):
    path = note_path(safe_note_name(name))
    if not path.exists():
        raise HTTPException(404, "Note not found.")
    path.unlink()
    index.rebuild()
    return {"deleted": name, "notes": index.list_notes()}


# ----------------------------------------------------------------------------- frontend
app.mount("/static", StaticFiles(directory=config.STATIC_DIR), name="static")


@app.get("/", include_in_schema=False)
def home():
    return FileResponse(config.STATIC_DIR / "index.html")
