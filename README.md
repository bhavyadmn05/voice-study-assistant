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
| `DEFAULT_ASR_MODEL`, `DEFAULT_LLM_MODEL` | first entry of `ASR_MODELS` / `LLM_MODELS` | Models pre-selected in the UI                                                                          |
| `ASR_LANGUAGE`                           | empty (auto-detect)                       | Optional language hint for Whisper, e.g. `en`                                                          |
| `TTS_LANG`                               | `en`                                      | Language of the gTTS voice                                                                             |
| `NOTES_DIR`                              | `data/notes`                              | Folder where notes are read from and uploaded to                                                       |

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
- **Privacy:** recorded audio is sent to Groq (hosted Whisper) for transcription and is not stored by this app. Typed or transcribed questions, recent chat history and the retrieved note excerpts are sent to Groq's LLM, and the text of each answer is sent to Google when the gTTS engine is used (the browser voice keeps it on the device). Uploaded notes are stored on the server disk until deleted or the instance restarts. The UI warns users not to upload sensitive documents.

## 8. Evaluation

Run the commands from the project root with `GROQ_API_KEY` set. Paste your numbers into the tables.

### 8.1 LLM and RAG (answerable / absent / ambiguous questions)

`python -m evaluation.rag_eval` — 15 questions in `evaluation/test_questions.json`: 8 answerable from the notes, 4 whose answer is absent, 3 ambiguous. Automatic scores (keyword match, retrieval hit@k, abstain rate, clarification rate) plus a **human rubric** (1–5 for correctness, groundedness, brevity) to be filled in the last column of `evaluation/results/rag_eval_responses.csv` (committed to the repo with the saved answers).

| Configuration        | Keyword score | Retrieval hit@3 | Absent: abstain rate | Ambiguous: clarify rate | Human score (1–5) | Mean latency (s) |
| -------------------- | ------------- | --------------- | -------------------- | ----------------------- | ----------------- | ---------------- |
| LLM A (20B), no RAG  | 0.94          | –               | 0.00                 | 1.00                    |                   | 2.52             |
| LLM A (20B), RAG     | 1.00          | 1.00            | 0.75                 | 1.00                    |                   | 6.65             |
| LLM B (120B), no RAG | 0.81          | –               | 0.00                 | 1.00                    |                   | 2.57             |
| LLM B (120B), RAG    | 1.00          | 1.00            | 1.00                 | 1.00                    |                   | 6.90             |

Notes on the abstain column: it is a phrase-matching heuristic (`evaluation/metrics.py`), so it was re-computed from the saved answers after the matcher was fixed to handle curly apostrophes and wordings such as "the notes do not specify". The no-RAG rows are 0.00 by design (the model has no notes to cite). The only RAG miss is question N4 with the 20B model, which asked "Which lab are you referring to?" instead of saying the notes do not give the answer. Keyword scores are also rough proxies, so the human rubric is the final judge.

### 8.2 Speech recognition (ASR): WER and latency

`python -m evaluation.asr_eval` transcribes every clip listed in `evaluation/audio/references.json` (24 clips) with each Whisper model and reports word error rate (WER) and latency. The audio clips themselves are **not committed** (`*.m4a`, `*.wav` etc. are git-ignored to keep the repo small and private): record your own clips with the file names in `references.json`, put them in `evaluation/audio/`, then run the command with `GROQ_API_KEY` set. Results are written to `evaluation/results/asr_results.csv`.

| ASR model              | Mean WER | Mean latency (s) | Notes (accents, noise, technical words) |
| ---------------------- | -------- | ---------------- | --------------------------------------- |
| whisper-large-v3-turbo |          |                  |                                         |
| whisper-large-v3       |          |                  |                                         |

### 8.3 End-to-end latency and TTS engines

Use the timing line under each answer in the UI. Record the mean of 10 questions per stage (ASR, retrieval, LLM, TTS, total) for each configuration.
`python -m evaluation.tts_eval` measures server-side gTTS latency and audio size on 8 sample answers. The browser voice adds no server time (the server skips TTS), so compare it against gTTS in the UI: the "total" time drops by the gTTS time, but voice quality and availability depend on the user's device.

| TTS engine    | Mean server latency (s)       | Notes (voice quality, offline use, browser support) |
| ------------- | ----------------------------- | --------------------------------------------------- |
| gTTS (server) | 1.14 (median 1.06, 8 samples) | Same MP3 voice in every browser; needs internet from the server; 46–74 KB per answer; adds about a second before audio plays |
| Browser voice | ~0                            | No server call or audio download; voice and quality depend on the user's device and browser |

### 8.4 Retrieval sanity check (already run on the sample notes)

With the default chunking, the correct note was ranked first for all 8 answerable test questions. A similarity threshold alone cannot reliably tell
"absent" questions from "answerable" ones (lexical overlap such as the word "learning" still produces matches), which is why the LLM prompt also instructs the model to say when the notes do not contain the answer. In the saved sweep all 4 absent questions still retrieve some notes, so abstaining is done by the LLM itself; the abstain-rate column above measures how well that works (0.75 for the 20B model and 1.00 for the 120B model with RAG).

### 8.5 Discussion points for the report

- Does retrieval fix questions that depend on course-specific facts (80/10/10 split, Adam with 0.001)? Compare the no-RAG and RAG rows.
- Does the larger LLM/ASR model justify its extra latency in a voice product?
- Failure cases: noisy audio, accents, technical words mis-heard by ASR (e.g. "LSTM"), vague questions, hallucinated answers, lexical-retrieval misses.

## 9. Limitations

- TF-IDF matches words, not meaning, so paraphrased questions can miss the right note (a neural embedding model is the natural upgrade and a good extra experiment).
- The assistant depends on external APIs (rate limits, availability, model changes) and on gTTS, which needs internet access.
- The default LLMs are reasoning models; their hidden thinking uses part of the token budget, so very short budgets can give empty answers (the app retries once with a larger budget).
- Answers can be wrong or incomplete; the app is an educational prototype, not an authority.
- Recordings are limited to about 30 seconds / 5 MB; there is no user login or per-user rate limiting; scanned (image-only) PDFs are not supported.
- English only by default (set `TTS_LANG` and `ASR_LANGUAGE` to change the voice and Whisper language).

## 10. Troubleshooting

- **Microphone blocked:** allow it in the browser's site settings; it needs `localhost` or HTTPS.
- **"AI service is busy":** a rate limit was hit; wait a few seconds or switch model.
- **"GROQ_API_KEY is not set":** create `.env` locally or set the secret on the host.
- **No voice but text appears:** gTTS could not reach the internet; the browser voice is used as a fallback.
