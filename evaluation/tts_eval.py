"""Measure server-side text-to-speech latency (gTTS) on typical assistant answers.

Run from the project root (needs internet access, no API key):
  python -m evaluation.tts_eval

The browser-voice engine runs on the user's device, so the server spends ~0 s on it; compare the two
engines using the timing line in the web UI and record voice quality in the README table.
"""
import csv
import statistics
import time
from pathlib import Path

from app import tts

ROOT = Path(__file__).resolve().parent

SAMPLES = [
    "The three gates in an LSTM are the forget gate, the input gate and the output gate.",
    "According to the backpropagation notes, the lab recommends the Adam optimiser with a learning rate of 0.001.",
    "Max pooling keeps the largest value in each small window, which reduces the size of the feature map.",
    "Word error rate counts substitutions, deletions and insertions, divided by the number of reference words.",
    "That is not in your notes. As general knowledge, reinforcement learning uses rewards to guide an agent.",
    "Dropout randomly switches off neurons during training, and the notes suggest a rate of about 0.5.",
    "The lab recommends an eighty, ten, ten split for training, validation and test data.",
    "Whisper was trained on about six hundred and eighty thousand hours of labelled audio.",
]


def main() -> None:
    rows = []
    for text in SAMPLES:
        start = time.perf_counter()
        try:
            audio = tts.synthesize(text)
        except Exception as exc:
            print(f"error: {exc}")
            continue
        latency = time.perf_counter() - start
        rows.append({"chars": len(text), "latency_s": round(latency, 2), "audio_kb": round(len(audio) / 1024, 1)})
        print(f"{len(text):4d} chars  {latency:5.2f}s  {rows[-1]['audio_kb']} KB")
        time.sleep(0.5)
    if not rows:
        raise SystemExit("No samples synthesised. Check the internet connection.")
    out = ROOT / "results" / "tts_results.csv"
    out.parent.mkdir(exist_ok=True)
    with out.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["chars", "latency_s", "audio_kb"])
        writer.writeheader()
        writer.writerows(rows)
    lat = [r["latency_s"] for r in rows]
    print(f"\ngTTS: mean {statistics.mean(lat):.2f}s, median {statistics.median(lat):.2f}s over {len(rows)} samples -> {out}")


if __name__ == "__main__":
    main()
