"""Offline tests of the HTTP API (no API key, no network): the AI calls are replaced by fakes.

They prove the backend rejects invalid input with a clear message instead of crashing,
which is the "handling of invalid inputs or errors" part of the web-interface criteria.
Run with:  pytest -q
"""
import json

import groq
import httpx
import pytest
from fastapi.testclient import TestClient

from app import asr, config, llm, main, tts

GOOD_AUDIO = ("speech.webm", b"x" * 2000, "audio/webm")   # > 1000 bytes so it passes the "empty" check


@pytest.fixture()
def client(monkeypatch, tmp_path):
    # Fake the three external services so tests are fast, free and deterministic.
    monkeypatch.setattr(asr, "transcribe", lambda data, name, model, language=None: "what is max pooling")
    monkeypatch.setattr(llm, "generate", lambda q, history, model, chunks, use_rag: f"Fake answer to: {q}")
    monkeypatch.setattr(tts, "synthesize", lambda text, lang=None: b"FAKEMP3")
    # Use an empty temporary notes folder so upload/delete tests never touch the real notes.
    monkeypatch.setattr(config, "NOTES_DIR", tmp_path)
    monkeypatch.setattr(main.index, "notes_dir", tmp_path)
    with TestClient(main.app) as c:
        yield c


# ------------------------------------------------------------------ happy paths
def test_health_reports_status(client):
    body = client.get("/api/health").json()
    assert body["status"] == "ok" and "chunks_indexed" in body
    assert "gsk_" not in json.dumps(body)            # the key must never be exposed


def test_voice_pipeline_returns_transcript_answer_audio_and_timings(client):
    r = client.post("/api/chat/voice", files={"audio": GOOD_AUDIO}, data={"use_rag": "false"})
    assert r.status_code == 200
    body = r.json()
    assert body["transcript"] == "what is max pooling"
    assert body["answer"].startswith("Fake answer")
    assert body["audio_b64"]                         # gTTS (faked) audio is returned as base64
    assert {"asr_ms", "llm_ms", "tts_ms", "total_ms"} <= set(body["timings"])


def test_text_pipeline_and_browser_tts_skips_server_audio(client):
    r = client.post("/api/chat/text", json={"message": "hello", "tts_engine": "browser", "use_rag": False})
    assert r.status_code == 200
    assert r.json()["audio_b64"] is None and "tts_ms" not in r.json()["timings"]


# ------------------------------------------------------------------ invalid input
def test_empty_or_whitespace_message_rejected(client):
    assert client.post("/api/chat/text", json={"message": ""}).status_code == 422
    assert client.post("/api/chat/text", json={"message": "   "}).status_code == 422


def test_overlong_message_rejected(client):
    r = client.post("/api/chat/text", json={"message": "a" * (config.MAX_QUESTION_CHARS + 1)})
    assert r.status_code == 422


def test_unknown_model_rejected_with_helpful_message(client):
    r = client.post("/api/chat/text", json={"message": "hi", "llm_model": "does-not-exist"})
    assert r.status_code == 422 and "Choose one of" in r.json()["detail"]


def test_non_audio_file_rejected(client):
    r = client.post("/api/chat/voice", files={"audio": ("notes.pdf", b"x" * 2000, "application/pdf")})
    assert r.status_code == 422 and "audio" in r.json()["detail"].lower()


def test_tiny_recording_rejected_as_empty(client):
    r = client.post("/api/chat/voice", files={"audio": ("speech.webm", b"x" * 10, "audio/webm")})
    assert r.status_code == 422 and "empty" in r.json()["detail"].lower()


def test_oversized_recording_rejected(client):
    big = b"x" * (config.MAX_AUDIO_BYTES + 10)
    r = client.post("/api/chat/voice", files={"audio": ("speech.webm", big, "audio/webm")})
    assert r.status_code == 413


def test_malformed_history_rejected(client):
    r = client.post("/api/chat/voice", files={"audio": GOOD_AUDIO}, data={"history": "not json"})
    assert r.status_code == 422


def test_silence_gives_friendly_error(client, monkeypatch):
    monkeypatch.setattr(asr, "transcribe", lambda *a, **k: "")
    r = client.post("/api/chat/voice", files={"audio": GOOD_AUDIO})
    assert r.status_code == 422 and "could not hear" in r.json()["detail"].lower()


# ------------------------------------------------------------------ provider failures
def _status_error(cls, code):
    request = httpx.Request("POST", "https://api.groq.com/x")
    return cls("boom", response=httpx.Response(code, request=request), body=None)


def test_rate_limit_maps_to_429(client, monkeypatch):
    def limited(*a, **k):
        raise _status_error(groq.RateLimitError, 429)
    monkeypatch.setattr(llm, "generate", limited)
    r = client.post("/api/chat/text", json={"message": "hi"})
    assert r.status_code == 429 and "busy" in r.json()["detail"].lower()


def test_tts_failure_degrades_to_text_with_warning(client, monkeypatch):
    def broken(*a, **k):
        raise RuntimeError("no internet")
    monkeypatch.setattr(tts, "synthesize", broken)
    r = client.post("/api/chat/text", json={"message": "hi", "use_rag": False})
    assert r.status_code == 200 and r.json()["audio_b64"] is None and r.json()["warning"]


# ------------------------------------------------------------------ notes management
def test_upload_list_delete_note(client):
    text = b"Gradient descent updates weights using the learning rate. " * 5
    r = client.post("/api/notes", files={"file": ("my notes.txt", text, "text/plain")})
    assert r.status_code == 200 and r.json()["uploaded"] == "my_notes.txt"   # spaces sanitised
    assert client.get("/api/notes").json()["total_chunks"] >= 1
    assert client.delete("/api/notes/my_notes.txt").status_code == 200
    assert client.delete("/api/notes/my_notes.txt").status_code == 404


def test_upload_rejects_wrong_type_and_empty_file(client):
    assert client.post("/api/notes", files={"file": ("virus.exe", b"abc", "application/octet-stream")}).status_code == 422
    assert client.post("/api/notes", files={"file": ("empty.txt", b"", "text/plain")}).status_code == 422


def test_path_traversal_filename_is_neutralised(client, tmp_path):
    r = client.post("/api/notes", files={"file": ("../../evil.txt", b"hello world " * 20, "text/plain")})
    assert r.status_code == 200 and r.json()["uploaded"] == "evil.txt"
    assert (tmp_path / "evil.txt").exists()          # saved inside the notes folder, not outside it


def test_long_previous_answer_does_not_break_the_next_question(client):
    history = [{"role": "assistant", "content": "a" * (config.MAX_QUESTION_CHARS + 500)}]
    assert client.post("/api/chat/text", json={"message": "hi", "history": history}).status_code == 200
    r = client.post("/api/chat/voice", files={"audio": GOOD_AUDIO}, data={"history": json.dumps(history)})
    assert r.status_code == 200


def test_bad_upload_does_not_destroy_existing_note(client, tmp_path):
    good = b"Gradient descent updates weights using the learning rate. " * 5
    client.post("/api/notes", files={"file": ("keep.txt", good, "text/plain")})
    r = client.post("/api/notes", files={"file": ("keep.txt", b"   ", "text/plain")})
    assert r.status_code == 422
    assert (tmp_path / "keep.txt").read_bytes() == good
