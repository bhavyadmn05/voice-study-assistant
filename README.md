# Voice Study Assistant — Voice-Based AI Assistant (Project #33)

**Course:** Neural Networks and Deep Learning Lab — Mini AI Product Development Project
**Team:** _Student 1 name (roll no.)_, _Student 2 name (roll no.)_
**Live demo:** _paste your public URL here after deployment_
**Repository:** _paste your GitHub URL here_

A web app you can talk to. You ask a question by voice; the system transcribes it (**ASR**), looks up the
answer in your own course notes (**retrieval / RAG**), reasons with an **LLM**, and replies by voice (**TTS**).
It shows the transcript, the answer, the source notes used, and the time taken by every stage.

## 1. Why this is more than an LLM wrapper

| Component          | What we built                                                                                                        | Why                                                                |
| ------------------ | -------------------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------ |
| Speech recognition | Whisper (two model sizes, selectable in the UI)                                                                      | Speech is the input modality; we compare latency of the two models |
| Retrieval (RAG)    | Notes ingestion, chunking, TF-IDF indexing, top-k retrieval with a relevance threshold                               | Grounds answers in the student's notes and shows citations         |
| LLM reasoning      | Two open LLMs, selectable, with a grounded prompt that abstains or asks for clarification                            | Compared with and without RAG                                      |
| Speech synthesis   | Two selectable engines: gTTS (server MP3) and the browser's built-in voice; automatic browser fallback if gTTS fails | Spoken reply; we compare latency of both engines                   |
| Product layer      | FastAPI backend, validation, error messages, notes upload/delete, latency display                                    | Required by the guidelines                                         |

## 2. Architecture

```mermaid
flowchart LR
  U[Browser: mic, text box, player] -->|audio / text| API[FastAPI backend]
  API --> ASR[1. ASR - Whisper]
  ASR -->|transcript| R[2a. Retrieval - TF-IDF over notes]
  N[(Notes: .txt .md .pdf)] --> R
  R -->|top-k chunks + scores| L[2b. LLM - Llama via Groq]
  L -->|answer| T[3. TTS - gTTS]
  T -->|MP3 + transcript + sources + timings| U
```

Backend layout: `app/main.py` (API, validation, errors) · `app/asr.py` · `app/rag.py` · `app/llm.py` · `app/tts.py` · `app/config.py`.
Frontend: `static/` (plain HTML/CSS/JS, `MediaRecorder` API). Evaluation: `evaluation/`. Tests: `tests/`.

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

Run the offline unit tests (no key needed): `pytest -q`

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

| Method & path                                                   | Purpose                                                                                                                          |
| --------------------------------------------------------------- | -------------------------------------------------------------------------------------------------------------------------------- |
| `POST /api/chat/voice`                                          | multipart: `audio`, `asr_model`, `llm_model`, `use_rag`, `speak`, `history` → transcript, answer, sources, MP3 (base64), timings |
| `POST /api/chat/text`                                           | same pipeline from typed text (JSON body)                                                                                        |
| `GET /api/notes`, `POST /api/notes`, `DELETE /api/notes/{name}` | manage the knowledge base                                                                                                        |
| `GET /api/config`, `GET /api/health`                            | UI settings and health check                                                                                                     |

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

- **Knowledge base:** five short lab-note files in `data/notes/`, written by the team for this project (about 1,000 words in total). Students can upload their own `.txt/.md/.pdf` notes.
- **Preprocessing:** text extraction (pypdf for PDFs) → whitespace/markdown clean-up → overlapping 120-word chunks → TF-IDF index (unigrams + bigrams, English stop words removed), rebuilt in memory when notes change.
- **Privacy:** audio is sent to the speech provider for transcription and is not stored by this app; uploaded notes are stored on the server disk until deleted. The UI warns users not to upload sensitive documents.

## 8. Evaluation

Run the commands from the project root with `GROQ_API_KEY` set. Paste your numbers into the tables.

### 8.1 LLM and RAG (answerable / absent / ambiguous questions)

`python -m evaluation.rag_eval` — 15 questions in `evaluation/test_questions.json`: 8 answerable from the notes, 4 whose answer is absent, 3 ambiguous. Automatic scores (keyword match, retrieval hit@k, abstain rate, clarification rate) plus a **human rubric** (1–5 for correctness, groundedness, brevity) filled in `evaluation/results/rag_eval_responses.csv`.

| Configuration        | Keyword score | Retrieval hit@3 | Absent: abstain rate | Ambiguous: clarify rate | Human score (1–5) | Mean latency (s) |
| -------------------- | ------------- | --------------- | -------------------- | ----------------------- | ----------------- | ---------------- |
| LLM A (20B), no RAG  | 0.94          | –               | 0.00                 | 1.00                    |                   | 2.52             |
| LLM A (20B), RAG     | 1.00          | 1.00            | 0.00                 | 1.00                    |                   | 6.65             |
| LLM B (120B), no RAG | 0.81          | –               | 0.00                 | 1.00                    |                   | 2.57             |
| LLM B (120B), RAG    | 1.00          | 1.00            | 0.00                 | 1.00                    |                   | 6.90             |

### 8.2 End-to-end latency and TTS engines

Use the timing line under each answer in the UI. Record the mean of 10 questions per stage (ASR, retrieval, LLM, TTS, total) for each configuration.
`python -m evaluation.tts_eval` measures server-side gTTS latency and audio size on 8 sample answers. The browser voice adds no server time (the server skips TTS), so compare it against gTTS in the UI: the "total" time drops by the gTTS time, but voice quality and availability depend on the user's device.

| TTS engine    | Mean server latency (s)       | Notes (voice quality, offline use, browser support) |
| ------------- | ----------------------------- | --------------------------------------------------- |
| gTTS (server) | 1.14 (median 1.06, 8 samples) |                                                     |
| Browser voice | ~0                            |                                                     |

### 8.3 Retrieval sanity check (already run on the sample notes)

With the default chunking, the correct note was ranked first for all 8 answerable test questions. A similarity threshold alone cannot reliably tell
"absent" questions from "answerable" ones (lexical overlap such as the word "learning" still produces matches), which is why the LLM prompt also instructs the model to say when the notes do not contain the answer. The abstain-rate column above measures how well that works.

### 8.4 Discussion points for the report

- Does retrieval fix questions that depend on course-specific facts (80/10/10 split, Adam with 0.001)? Compare the no-RAG and RAG rows.
- Does the larger LLM/ASR model justify its extra latency in a voice product?
- Failure cases: noisy audio, accents, technical words mis-heard by ASR (e.g. "LSTM"), vague questions, hallucinated answers, lexical-retrieval misses.

## 9. Limitations

- TF-IDF matches words, not meaning, so paraphrased questions can miss the right note (a neural embedding model is the natural upgrade and a good extra experiment).
- The assistant depends on external APIs (rate limits, availability, model changes) and on gTTS, which needs internet access.
- The default LLMs are reasoning models; their hidden thinking uses part of the token budget, so very short budgets can give empty answers (the app retries once with a larger budget).
- Answers can be wrong or incomplete; the app is an educational prototype, not an authority.
- Recordings are limited to about 30 seconds / 5 MB; there is no user login or per-user rate limiting; scanned (image-only) PDFs are not supported.
- English only by default (`TTS_LANG` and Whisper language settings can be changed).

## 10. Suggested team split and commit plan

| Student 1 (backend + evaluation)                        | Student 2 (frontend + knowledge base + deployment)          |
| ------------------------------------------------------- | ----------------------------------------------------------- |
| `app/asr.py`, `app/llm.py`, `app/tts.py`, `app/main.py` | `static/` UI, mic recording, playback, error handling       |
| `evaluation/` scripts, result tables                    | `app/rag.py`, notes, `tests/`, retrieval tuning             |
| API documentation                                       | README, architecture diagram, Render deployment, demo video |

Each person should commit their own parts with meaningful messages (for example `feat: add Whisper transcription endpoint`, `test: add retrieval unit tests`, `docs: add evaluation tables`).

## 11. Troubleshooting

- **Microphone blocked:** allow it in the browser's site settings; it needs `localhost` or HTTPS.
- **"AI service is busy":** a rate limit was hit; wait a few seconds or switch model.
- **"GROQ_API_KEY is not set":** create `.env` locally or set the secret on the host.
- **No voice but text appears:** gTTS could not reach the internet; the browser voice is used as a fallback.
