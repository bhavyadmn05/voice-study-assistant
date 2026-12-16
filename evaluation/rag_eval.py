"""Compare LLM configurations with and without retrieval (RAG) on answerable / absent / ambiguous questions.

Run from the project root (needs GROQ_API_KEY):
  python -m evaluation.rag_eval
  python -m evaluation.rag_eval --models openai/gpt-oss-20b openai/gpt-oss-120b --delay 2

Automatic scores are rough proxies. Also read evaluation/results/rag_eval_responses.csv and give each
answer a 1-5 human rubric score (correctness, groundedness, brevity) for the report.
"""
import argparse
import csv
import json
import statistics
import time
from pathlib import Path

from app import config, llm
from app.rag import NotesIndex
from evaluation.metrics import abstained, asked_clarification, keyword_score

ROOT = Path(__file__).resolve().parent


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--questions", type=Path, default=ROOT / "test_questions.json")
    parser.add_argument("--models", nargs="+", default=config.LLM_MODELS)
    parser.add_argument("--delay", type=float, default=1.5, help="seconds between API calls (rate limits)")
    args = parser.parse_args()

    questions = json.loads(args.questions.read_text(encoding="utf-8"))
    index = NotesIndex(config.NOTES_DIR, config.CHUNK_WORDS, config.CHUNK_OVERLAP)
    index.rebuild()
    print(f"Indexed {len(index.chunks)} chunks.\n")

    rows = []
    for model in args.models:
        for use_rag in (False, True):
            config_name = f"{model} | {'RAG' if use_rag else 'no-RAG'}"
            for q in questions:
                chunks = index.search(q["question"], config.TOP_K, config.RELEVANCE_THRESHOLD) if use_rag else []
                start = time.perf_counter()
                try:
                    answer = llm.generate(q["question"], [], model, chunks, use_rag)
                except Exception as exc:
                    print(f"error ({config_name}, {q['id']}): {exc}")
                    continue
                latency = time.perf_counter() - start
                sources = [c["source"] for c in chunks]
                rows.append({
                    "config": config_name, "model": model, "rag": use_rag, "id": q["id"], "type": q["type"],
                    "question": q["question"], "answer": answer, "sources": ";".join(sorted(set(sources))),
                    "keyword_score": round(keyword_score(answer, q["expected_keywords"]), 2) if q["type"] == "answerable" else "",
                    "retrieval_hit": int(q["expected_source"] in sources) if q["type"] == "answerable" and use_rag else "",
                    "abstained": int(abstained(answer)) if q["type"] == "absent" else "",
                    "clarified": int(asked_clarification(answer)) if q["type"] == "ambiguous" else "",
                    "latency_s": round(latency, 2), "human_score_1to5": "",
                })
                print(f"{config_name:50s} {q['id']:3s} {latency:5.2f}s")
                time.sleep(args.delay)

    out = ROOT / "results" / "rag_eval_responses.csv"
    out.parent.mkdir(exist_ok=True)
    if rows:
        with out.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            writer.writerows(rows)

    def mean(values):
        values = [float(v) for v in values if v != ""]
        return f"{statistics.mean(values):.2f}" if values else "-"

    print("\n| Configuration | Answerable: keyword score | Retrieval hit@k | Absent: abstain rate | Ambiguous: clarify rate | Mean latency (s) |")
    print("|---|---|---|---|---|---|")
    for name in dict.fromkeys(r["config"] for r in rows):
        mine = [r for r in rows if r["config"] == name]
        print(f"| {name} | {mean(r['keyword_score'] for r in mine)} | {mean(r['retrieval_hit'] for r in mine)} | "
              f"{mean(r['abstained'] for r in mine)} | {mean(r['clarified'] for r in mine)} | {mean(r['latency_s'] for r in mine)} |")
    print(f"\nAll responses saved to {out} (add human scores in the last column).")


if __name__ == "__main__":
    main()
