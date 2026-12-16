"""Retrieval over the student's notes: ingestion -> chunking -> TF-IDF indexing -> retrieval.

TF-IDF is used instead of a neural embedding model so the app fits in a free 512 MB host with no
GPU. The `search` method returns a relevance score; chunks below the threshold are dropped. A score
alone cannot reliably tell "absent" questions from answerable ones (word overlap still produces
matches), so the LLM prompt also tells the model to say when the notes do not contain the answer.
"""
import re
import threading
from dataclasses import dataclass
from pathlib import Path

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import linear_kernel

from . import config


@dataclass
class Chunk:
    source: str
    text: str


def read_note(path: Path) -> str:
    suffix = path.suffix.lower()
    if suffix in {".txt", ".md"}:
        return path.read_text(encoding="utf-8", errors="ignore")
    if suffix == ".pdf":
        from pypdf import PdfReader

        reader = PdfReader(str(path))
        return "\n".join((page.extract_text() or "") for page in reader.pages)
    return ""


def chunk_text(text: str, size: int = 120, overlap: int = 30) -> list[str]:
    """Split text into overlapping windows of `size` words."""
    words = re.sub(r"[#*`>]", " ", text).split()
    if not words:
        return []
    step = max(1, size - overlap)
    chunks = []
    for start in range(0, len(words), step):
        window = words[start : start + size]
        # Skip a tiny trailing fragment that is already covered by the previous overlap.
        if chunks and len(window) <= overlap:
            break
        chunks.append(" ".join(window))
    return chunks


class NotesIndex:
    def __init__(self, notes_dir: Path, chunk_words: int = 120, overlap: int = 30):
        self.notes_dir = Path(notes_dir)
        self.chunk_words = chunk_words
        self.overlap = overlap
        self.chunks: list[Chunk] = []
        self._vectorizer: TfidfVectorizer | None = None
        self._matrix = None
        self._lock = threading.Lock()

    def rebuild(self) -> None:
        chunks: list[Chunk] = []
        if self.notes_dir.exists():
            for path in sorted(self.notes_dir.iterdir()):
                if path.suffix.lower() not in config.ALLOWED_NOTE_EXTENSIONS:
                    continue
                try:
                    text = read_note(path)
                except Exception:  # a corrupt PDF must not break the whole index
                    continue
                for piece in chunk_text(text, self.chunk_words, self.overlap):
                    chunks.append(Chunk(source=path.name, text=piece))
        vectorizer, matrix = None, None
        if chunks:
            vectorizer = TfidfVectorizer(stop_words="english", ngram_range=(1, 2), sublinear_tf=True)
            matrix = vectorizer.fit_transform([c.text for c in chunks])
        with self._lock:
            self.chunks, self._vectorizer, self._matrix = chunks, vectorizer, matrix

    def search(self, query: str, k: int = 3, threshold: float = 0.10) -> list[dict]:
        with self._lock:
            if not self.chunks or self._vectorizer is None:
                return []
            scores = linear_kernel(self._vectorizer.transform([query]), self._matrix).ravel()
            order = scores.argsort()[::-1][:k]
            return [
                {"source": self.chunks[i].source, "text": self.chunks[i].text, "score": round(float(scores[i]), 3)}
                for i in order
                if scores[i] >= threshold
            ]

    def list_notes(self) -> list[dict]:
        counts: dict[str, int] = {}
        for chunk in self.chunks:
            counts[chunk.source] = counts.get(chunk.source, 0) + 1
        return [{"name": name, "chunks": n} for name, n in sorted(counts.items())]
