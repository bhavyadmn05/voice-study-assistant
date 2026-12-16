# Voice Study Assistant — Voice-Based AI Assistant (Project #33)

**Course:** Neural Networks and Deep Learning Lab — Mini AI Product Development Project
**Team:** _Student 1 name (roll no.)_, _Student 2 name (roll no.)_
**Live demo:** _paste your public URL here after deployment_
**Repository:** _paste your GitHub URL here_

A web app you can talk to. You ask a question by voice; the system transcribes it (**ASR**), looks up the
answer in your own course notes (**retrieval / RAG**), reasons with an **LLM**, and replies by voice (**TTS**).
It shows the transcript, the answer, the source notes used, and the time taken by every stage.

## 1. Why this is more than an LLM wrapper

| Component          | What we built                                                                                                        | Why                                                                 |
| ------------------ | -------------------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------- |
| Speech recognition | Whisper (two model sizes, selectable in the UI)                                                                      | Speech is the input modality; we compare accuracy (WER) and latency |
| Retrieval (RAG)    | Notes ingestion, chunking, TF-IDF indexing, top-k retrieval with a relevance threshold                               | Grounds answers in the student's notes and shows citations          |
| LLM reasoning      | Two open LLMs, selectable, with a grounded prompt that abstains or asks for clarification                            | Compared with and without RAG                                       |
| Speech synthesis   | Two selectable engines: gTTS (server MP3) and the browser's built-in voice; automatic browser fallback if gTTS fails | Spoken reply; we compare latency of both engines                    |
| Product layer      | FastAPI backend, validation, error messages, notes upload/delete, latency display                                    | Required by the guidelines                                          |

## 2. Architecture

The following diagram illustrates the overall system architecture and the flow of data through the Voice Study Assistant.

<p align="center">
  <img src="image.png" alt="Voice Study Assistant Architecture" width="100%">
</p>

## 3. Run locally

```bash
python -m venv .venv
source .venv/bin/activate            # Windows: .venv\Scripts\activate
pip install -r requirements-dev.txt
cp .env.example .env                 # Windows: copy .env.example .env  -> then paste your GROQ_API_KEY
uvicorn app.main:app --reload
```

Open http://localhost:8000. Browsers allow the microphone on `localhost` and on HTTPS sites only.
Get a free API key at https://console.groq.com (check its current free-tier limits and model list).

Run the offline tests (no key needed, 31 tests incl. API validation): `pytest -q`

## 4. Configuration (environment variables)

| Variable                                 | Default                                   | Meaning                                                                                                |
| ---------------------------------------- | ----------------------------------------- | ------------------------------------------------------------------------------------------------------ |
| `GROQ_API_KEY`                           | — (required)                              | Secret key. Keep it in `.env` / the host's secret settings, never in Git                               |
| `ASR_MODELS`                             | `whisper-large-v3-turbo,whisper-large-v3` | The two ASR configurations to compare                                                                  |
| `LLM_MODELS`                             | `openai/gpt-oss-20b,openai/gpt-oss-120b`  | The two LLM configurations to compare                                                                  |
| `LLM_MAX_TOKENS`, `LLM_REASONING_EFFORT` | `600`, `low`                              | Token budget and reasoning effort for gpt-oss models (their hidden thinking counts against the budget) |
| `DEFAULT_TTS_ENGINE`                     | `gtts`                                    | `gtts` (server voice) or `browser` (browser voice, no server delay)                                    |
| `TOP_K`, `RELEVANCE_THRESHOLD`           | `3`, `0.08`                               | Retrieval settings                                                                                     |
| `CHUNK_WORDS`, `CHUNK_OVERLAP`           | `120`, `30`                               | Chunking settings                                                                                      |
| `MAX_AUDIO_MB`, `MAX_UPLOAD_MB`          | `5`, `5`                                  | Input size limits                                                                                      |

Model names change over time. If a model is retired, pick a replacement from the provider's model list and set the variable.

## 5. API

| Method & path                                                   | Purpose                                                                                                                                        |
| --------------------------------------------------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------- |
| `POST /api/chat/voice`                                          | multipart: `audio`, `asr_model`, `llm_model`, `use_rag`, `speak`, `tts_engine`, `history` → transcript, answer, sources, MP3 (base64), timings |
| `POST /api/chat/text`                                           | same pipeline from typed text (JSON body)                                                                                                      |
| `GET /api/notes`, `POST /api/notes`, `DELETE /api/notes/{name}` | manage the knowledge base                                                                                                                      |
| `GET /api/config`, `GET /api/health`                            | UI settings and health check                                                                                                                   |

Interactive docs: `/docs`.

## 6. Deploy (Render, free web service)

1. Push the repo to GitHub (do **not** commit `.env`).
2. In Render choose **New → Blueprint** (uses `render.yaml`) or **New → Web Service** with
   build command `pip install -r requirements.txt` and start command `uvicorn app.main:app --host 0.0.0.0 --port $PORT`.
3. Add the secret `GROQ_API_KEY` under **Environment**.
4. Open the public URL and test the microphone there (HTTPS is required).

Notes: free instances sleep when idle, so the first request can be slow, and the disk is temporary, so uploaded notes
disappear on redeploy (the sample notes in `data/notes/` are part of the repo). The app avoids heavy local models and `ffmpeg` so it fits in small memory limits.
Check the host's current free-tier limits before the demo.

## 7. Dataset and data management

- **Knowledge base:** short lab-note files in `data/notes/` (backpropagation, CNNs, RNNs/transformers, overfitting, speech AI, lab rules) written by the team for this project. Students can upload their own `.txt/.md/.pdf` notes.
- **Preprocessing:** text extraction (pypdf for PDFs) → whitespace/markdown clean-up → overlapping 120-word chunks → TF-IDF index (unigrams + bigrams, English stop words removed), rebuilt in memory when notes change.
- **ASR test audio:** clips recorded by the team (see Evaluation). No personal or third-party private data is used.
- **Privacy:** audio is sent to the speech provider for transcription and is not stored by this app; uploaded notes are stored on the server disk until deleted. The UI warns users not to upload sensitive documents.

## 8. Evaluation

Run the commands from the project root with `GROQ_API_KEY` set. Paste your numbers into the tables.

### 8.1 Speech recognition (WER and latency)

`python -m evaluation.asr_eval` — protocol: 20–30 clips recorded by both team members (different speakers, speeds, a few with background noise), reference sentences in `evaluation/audio/references.json`.

| ASR model              | Clips | Mean WER | Median WER | Mean latency (s) |
| ---------------------- | ----- | -------- | ---------- | ---------------- |
| whisper-large-v3-turbo | pending | pending  | pending    | pending          |
| whisper-large-v3       | pending | pending  | pending    | pending          |

_Status: not run yet. The 24 clips to record (script and `references.json`) are prepared; fill this table after running `python -m evaluation.asr_eval`._

### 8.2 LLM and RAG (answerable / absent / ambiguous questions)

`python -m evaluation.rag_eval` — 15 questions in `evaluation/test_questions.json`: 8 answerable from the notes, 4 whose answer is absent, 3 ambiguous. Automatic scores (keyword match, retrieval hit@k, abstain rate, clarification rate) plus a **human rubric** (1–5 for correctness, groundedness, brevity) filled in `evaluation/results/rag_eval_responses.csv`.

| Configuration        | Keyword score | Retrieval hit@3 | Absent: abstain rate | Ambiguous: clarify rate | Human score (1–5) | Mean latency (s) |
| -------------------- | ------------- | --------------- | -------------------- | ----------------------- | ----------------- | ---------------- |
| LLM A (20B), no RAG  | 0.81          | –               | 0/4 (0.00)           | 3/3 (1.00)              | pending           | pending          |
| LLM A (20B), RAG     | 1.00          | 1.00            | 3.5/4 (0.88)         | 3/3 (1.00)              | pending           | pending          |
| LLM B (120B), no RAG | 0.88          | –               | 0/4 (0.00)           | 3/3 (1.00)              | pending           | pending          |
| LLM B (120B), RAG    | 1.00          | 1.00            | 4/4 (1.00)           | 3/3 (1.00)              | pending           | pending          |

Results of `python -m evaluation.rag_eval` on the 15 test questions (8 answerable, 4 absent, 3 ambiguous); all answers are in `evaluation/results/rag_eval_responses.csv`.

- **Abstain rate was corrected by hand.** The script's phrase list missed wordings such as "the notes don't specify" and "don't mention", so it printed 0.00 for every row. Reading all 60 answers: with RAG every absent question was answered with "not in the notes" (20B once hedged: "I'm not sure from the notes. Which GPU are you referring to?", counted as 0.5). Without RAG the models never abstained; they asked "which lab are you referring to?" instead of answering (no invented answers, but also no "not in your notes").
- **Clarify rate** is genuine: every ambiguous question received a real clarifying question in all four configurations.
- **Latency is not reported yet.** Almost every call after the first 11 took about 6.5 s, which points to API rate-limit retries instead of real model speed. Re-measure with the timing line in the UI (or a rerun with a larger `--delay`) before filling this column.
- **Human score** column is pending (fill `human_score_1to5` in the CSV and average per configuration).

### 8.3 End-to-end latency and TTS engines

Use the timing line under each answer in the UI. Record the mean of 10 questions per stage (ASR, retrieval, LLM, TTS, total) for each configuration.
`python -m evaluation.tts_eval` measures server-side gTTS latency and audio size on 8 sample answers. The browser voice adds no server time (the server skips TTS), so compare it against gTTS in the UI: the "total" time drops by the gTTS time, but voice quality and availability depend on the user's device.

| TTS engine    | Mean server latency (s) | Notes (voice quality, offline use, browser support) |
| ------------- | ----------------------- | --------------------------------------------------- |
| gTTS (server) | 1.00 (median 0.99; 8 samples; audio 46-74 KB) | Needs internet; MP3 plays in every browser; the app falls back to the browser voice if gTTS fails |
| Browser voice | ~0                      | No server call; voice quality and availability depend on the user's device |

_Measured with `python -m evaluation.tts_eval` (`evaluation/results/tts_results.csv`). End-to-end per-stage latency from the UI (10 questions per configuration) is still to be recorded._

### 8.4 Retrieval sanity check (already run on the sample notes)

Measured offline on the 8 answerable questions with the default settings (120-word chunks, 30 overlap, top-3, threshold 0.08, 15 chunks): **hit@1 = hit@3 = MRR = 1.00**, and the retrieved text contained all expected keywords. The same result held for top-k = 1, 2, 3 and 5.

Absent and ambiguous questions cannot be separated by the threshold: answerable questions scored 0.098 to 0.262, absent ones 0.091 to 0.147, ambiguous ones 0.00 to 0.088. Raising the threshold to 0.16 removes the notes for all absent questions but drops answerable hit@3 to 0.50:

| Threshold | hit@3 (answerable) | Absent questions still given notes (of 4) | Ambiguous given notes (of 3) |
| --------- | ------------------ | ----------------------------------------- | ---------------------------- |
| 0.04 / 0.08 (default) | 1.00 | 4 | 2 |
| 0.12 | 0.88 | 3 | 0 |
| 0.16 | 0.50 | 0 | 0 |

Chunk size: 60 and 120 words gave hit@1 = 1.00; 80 words gave 0.88; 200 words lowered hit@3 to 0.88. Caveat: this is a small set (15 questions, 6 short notes), so it shows the pipeline works, not that retrieval is perfect on larger notes.

The earlier check agrees. A similarity threshold alone cannot reliably tell
"absent" questions from "answerable" ones (lexical overlap such as the word "learning" still produces matches), which is why the LLM prompt also instructs the model to say when the notes do not contain the answer. The abstain-rate column above measures how well that works.

### 8.5 Discussion points for the report

- Does retrieval fix questions that depend on course-specific facts (80/10/10 split, Adam with 0.001)? Compare the no-RAG and RAG rows.
- Does the larger LLM/ASR model justify its extra latency in a voice product?
- Failure cases: noisy audio, accents, technical words mis-heard by ASR (e.g. "LSTM"), vague questions, hallucinated answers, lexical-retrieval misses.

### 8.6 Findings so far

- **RAG fixes course-specific facts.** Keyword score rose from 0.81 (20B) and 0.88 (120B) without RAG to 1.00 with RAG. On the lab split question (A4) both models answered "70/15/15" without RAG; the notes say 80/10/10, and both were correct with RAG. Some no-RAG answers also claimed "the notes recommend ..." although no notes were provided.
- **The keyword score is a rough proxy:** 20B no-RAG got 0.5 on max pooling (A6) because it wrote "maximum" instead of "largest", although the answer was correct.
- **The threshold alone cannot detect absent questions**, so abstaining depends on the prompt; with RAG both models abstained correctly (120B 4/4, 20B 3.5/4).
- **Model size:** 120B and 20B scored the same on this set; 120B abstained slightly more cleanly. A model-size benefit is not visible here, while latency data is still pending.
- **Voice UX issue:** 120B sometimes reads file names aloud ("the rnn_transformers notes").
- **Still to do:** ASR WER/latency (clips not recorded yet), human scores, reliable latency numbers, end-to-end timing table.

## 9. Limitations

- TF-IDF matches words, not meaning, so paraphrased questions can miss the right note (a neural embedding model is the natural upgrade and a good extra experiment).
- The assistant depends on external APIs (rate limits, availability, model changes) and on gTTS, which needs internet access.
- The default LLMs are reasoning models; their hidden thinking uses part of the token budget, so very short budgets can give empty answers (the app retries once with a larger budget).
- Answers can be wrong or incomplete; the app is an educational prototype, not an authority.
- Recordings are limited to about 30 seconds / 5 MB; there is no user login or per-user rate limiting; scanned (image-only) PDFs are not supported.
- English only by default (`TTS_LANG` and Whisper language settings can be changed).

## 10. Troubleshooting

- **Microphone blocked:** allow it in the browser's site settings; it needs `localhost` or HTTPS.
- **"AI service is busy":** a rate limit was hit; wait a few seconds or switch model.
- **"GROQ_API_KEY is not set":** create `.env` locally or set the secret on the host.
- **No voice but text appears:** gTTS could not reach the internet; the browser voice is used as a fallback.
