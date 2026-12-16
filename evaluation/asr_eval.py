"""Compare speech-recognition configurations by word error rate (WER) and latency.

Setup (once):
  1. Record 20-30 short clips (3-10 s each) of sentences about the course topics. Vary speakers, accents,
     speaking speed and background noise. Save them in evaluation/audio/ (wav, mp3, m4a, webm or ogg).
  2. Create evaluation/audio/references.json mapping each file name to what was actually said:
       {"clip01.wav": "what are the three gates in an lstm", "clip02.wav": "how is word error rate calculated"}

Run from the project root:
  python -m evaluation.asr_eval
  python -m evaluation.asr_eval --models whisper-large-v3-turbo whisper-large-v3
"""
import argparse
import csv
import json
import statistics
import time
from pathlib import Path

from app import asr, config
from evaluation.metrics import word_error_rate

ROOT = Path(__file__).resolve().parent


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--audio-dir", type=Path, default=ROOT / "audio")
    parser.add_argument("--refs", type=Path, default=ROOT / "audio" / "references.json")
    parser.add_argument("--models", nargs="+", default=config.ASR_MODELS)
    parser.add_argument("--delay", type=float, default=1.0, help="seconds to wait between API calls (rate limits)")
    args = parser.parse_args()

    if not args.refs.exists():
        raise SystemExit(f"Missing {args.refs}. See the instructions at the top of this file.")
    references = json.loads(args.refs.read_text(encoding="utf-8"))
    rows = []
    for model in args.models:
        for name, reference in references.items():
            path = args.audio_dir / name
            if not path.exists():
                print(f"skip: {name} not found")
                continue
            start = time.perf_counter()
            try:
                hypothesis = asr.transcribe(path.read_bytes(), name, model)
            except Exception as exc:  # keep going: record the failure
                print(f"error on {name} with {model}: {exc}")
                continue
            latency = time.perf_counter() - start
            rows.append({"model": model, "clip": name, "reference": reference, "hypothesis": hypothesis,
                         "wer": round(word_error_rate(reference, hypothesis), 4), "latency_s": round(latency, 2)})
            print(f"{model:28s} {name:16s} WER={rows[-1]['wer']:.3f}  {latency:.2f}s")
            time.sleep(args.delay)

    out = ROOT / "results" / "asr_results.csv"
    out.parent.mkdir(exist_ok=True)
    with out.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["model", "clip", "reference", "hypothesis", "wer", "latency_s"])
        writer.writeheader()
        writer.writerows(rows)

    print("\n| ASR model | clips | mean WER | median WER | mean latency (s) |\n|---|---|---|---|---|")
    for model in args.models:
        mine = [r for r in rows if r["model"] == model]
        if mine:
            print(f"| {model} | {len(mine)} | {statistics.mean(r['wer'] for r in mine):.3f} | "
                  f"{statistics.median(r['wer'] for r in mine):.3f} | {statistics.mean(r['latency_s'] for r in mine):.2f} |")
    print(f"\nPer-clip results saved to {out}")


if __name__ == "__main__":
    main()
