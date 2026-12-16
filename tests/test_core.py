"""Offline unit tests (no API key needed). Run with:  pytest -q"""
from pathlib import Path

from app.rag import NotesIndex, chunk_text
from evaluation.metrics import abstained, keyword_score, word_error_rate

NOTES = Path(__file__).resolve().parent.parent / "data" / "notes"


def make_index() -> NotesIndex:
    index = NotesIndex(NOTES, 120, 30)
    index.rebuild()
    return index


def test_chunking_overlaps_and_covers_text():
    words = [f"w{i}" for i in range(300)]
    chunks = chunk_text(" ".join(words), size=100, overlap=20)
    assert len(chunks) >= 3
    assert chunks[0].split()[-20:] == chunks[1].split()[:20]
    assert "w299" in chunks[-1].split()


def test_chunking_empty_text():
    assert chunk_text("   ", 100, 20) == []


def test_index_builds_from_sample_notes():
    index = make_index()
    names = {n["name"] for n in index.list_notes()}
    assert {"backpropagation.md", "cnn.md", "speech_ai.md"} <= names


def test_retrieval_finds_right_source():
    index = make_index()
    cases = {
        "What are the three gates in an LSTM?": "rnn_transformers.md",
        "How is word error rate calculated?": "speech_ai.md",
        "What does max pooling do?": "cnn.md",
        "What split does the lab recommend for validation and test sets?": "overfitting_regularization.md",
    }
    for question, expected in cases.items():
        hits = index.search(question, k=3, threshold=0.05)
        assert hits and expected in [h["source"] for h in hits], question


def test_irrelevant_question_returns_nothing():
    index = make_index()
    assert index.search("Who is the instructor and what is the submission deadline?", k=3, threshold=0.10) == []


def test_wer_basic_cases():
    assert word_error_rate("the cat sat", "the cat sat") == 0.0
    assert abs(word_error_rate("the cat sat", "the bat sat") - 1 / 3) < 1e-9   # 1 substitution
    assert abs(word_error_rate("the cat sat", "the sat") - 1 / 3) < 1e-9       # 1 deletion
    assert abs(word_error_rate("the cat", "the big cat") - 1 / 2) < 1e-9       # 1 insertion
    assert word_error_rate("Hello, World!", "hello world") == 0.0              # punctuation/case ignored


def test_keyword_and_abstain_helpers():
    assert keyword_score("Adam with 0.001", ["adam", "0.001"]) == 1.0
    assert keyword_score("Adam", ["adam", "0.001"]) == 0.5
    assert abstained("That is not in your notes.")
    assert not abstained("The deadline is Friday.")
    assert abstained("The notes don\u2019t cover reinforcement learning reward functions.")
    assert abstained("The notes do not specify a deadline for submitting the lab project.")
