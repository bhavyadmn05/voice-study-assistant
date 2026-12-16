// Front-end logic: record audio, call the API, show the transcript/answer/sources, play the reply.
const MAX_RECORD_SECONDS = 30;
const MIN_RECORD_MS = 1000;   // anything shorter is treated as an accidental click
const MAX_HISTORY_TURNS = 6;

const $ = (id) => document.getElementById(id);
const els = {
  mic: $("mic"), micIcon: $("mic-icon"), status: $("status"), chat: $("chat"), banner: $("banner"),
  text: $("text-input"), send: $("send"), asr: $("asr-model"), llm: $("llm-model"), tts: $("tts-engine"),
  rag: $("use-rag"), speak: $("speak"), clear: $("clear"), notes: $("notes-list"), noteFile: $("note-file"),
};

let history = [];          // [{role, content}]
let recorder = null;
let chunks = [];
let stream = null;
let recordTimer = null;
let recordStart = 0;
let lastDurationMs = 0;   // length of the last recording, measured when the user clicked stop
let starting = false;     // true while the browser is still opening the microphone
let stopRequested = false; // user clicked stop before the microphone finished opening
let tick = null;
let busy = false;
let currentAudio = null;

// ---------------------------------------------------------------- helpers
function showError(message) {
  els.banner.textContent = message;
  els.banner.classList.remove("hidden");
}
function clearError() { els.banner.classList.add("hidden"); }
function setStatus(text) { els.status.textContent = text; }
function setBusy(value) {
  busy = value;
  els.mic.disabled = value;
  els.send.disabled = value;
}

async function api(path, options = {}) {
  let response;
  try {
    response = await fetch(path, options);
  } catch (err) {
    throw new Error("Cannot reach the server. Check your internet connection.");
  }
  let data = null;
  try { data = await response.json(); } catch (_) { /* non-JSON error body */ }
  if (!response.ok) {
    const detail = data && data.detail;
    const message = typeof detail === "string" ? detail : Array.isArray(detail) ? "Please check your input and try again." : `Server error (${response.status}).`;
    throw new Error(message);
  }
  return data;
}

function addMessage(role, text) {
  const empty = els.chat.querySelector(".empty");
  if (empty) empty.remove();
  const div = document.createElement("div");
  div.className = `msg ${role === "user" ? "user" : "bot"}`;
  const body = document.createElement("div");
  body.textContent = text;           // textContent: never inject model output as HTML
  div.appendChild(body);
  els.chat.appendChild(div);
  els.chat.scrollTop = els.chat.scrollHeight;
  return div;
}

function addMeta(div, result) {
  const meta = document.createElement("div");
  meta.className = "meta";
  if (result.sources && result.sources.length) {
    const label = document.createElement("span");
    label.textContent = "Sources: ";
    meta.appendChild(label);
    result.sources.forEach((s) => {
      const chip = document.createElement("span");
      chip.className = "chip";
      chip.textContent = `${s.source} (${s.score})`;
      chip.title = s.snippet;
      meta.appendChild(chip);
    });
    meta.appendChild(document.createElement("br"));
  } else if (result.rag_found_context === false) {
    meta.appendChild(document.createTextNode("No relevant notes found. "));
  }
  const t = result.timings || {};
  const parts = [];
  if (t.asr_ms != null) parts.push(`ASR ${t.asr_ms} ms`);
  if (t.retrieval_ms != null) parts.push(`retrieval ${t.retrieval_ms} ms`);
  if (t.llm_ms != null) parts.push(`LLM ${t.llm_ms} ms`);
  if (t.tts_ms != null) parts.push(`TTS ${t.tts_ms} ms`);
  else if (result.tts_engine === "browser") parts.push("TTS browser voice");
  if (t.total_ms != null) parts.push(`total ${t.total_ms} ms`);
  meta.appendChild(document.createTextNode(parts.join(" | ")));
  div.appendChild(meta);
}

function stopSpeaking() {
  if (currentAudio) { currentAudio.pause(); currentAudio = null; }
  if ("speechSynthesis" in window) window.speechSynthesis.cancel();
}

function playAnswer(result, div) {
  stopSpeaking();
  let play = null;
  if (result.audio_b64) {
    const audio = new Audio(`data:${result.audio_mime || "audio/mpeg"};base64,${result.audio_b64}`);
    play = () => { stopSpeaking(); currentAudio = audio; audio.currentTime = 0; return audio.play(); };
  } else if (els.speak.checked && "speechSynthesis" in window) {
    // Fallback: browser voice if server-side TTS failed.
    play = () => { window.speechSynthesis.cancel(); window.speechSynthesis.speak(new SpeechSynthesisUtterance(result.answer)); };
  }
  if (!play) return;
  const replay = document.createElement("button");
  replay.className = "secondary replay";
  replay.textContent = "Replay";
  replay.onclick = play;
  div.appendChild(replay);
  try { const p = play(); if (p && p.catch) p.catch(() => {}); } catch (_) { /* autoplay blocked: user can press Replay */ }
}

function handleResult(result, userDiv) {
  if (userDiv && result.transcript) userDiv.firstChild.textContent = result.transcript;
  history.push({ role: "user", content: result.transcript });
  history.push({ role: "assistant", content: result.answer });
  history = history.slice(-MAX_HISTORY_TURNS);
  const botDiv = addMessage("bot", result.answer);
  addMeta(botDiv, result);
  if (result.warning) showError(result.warning);
  if (els.speak.checked) playAnswer(result, botDiv);
}

// ---------------------------------------------------------------- recording
function pickMimeType() {
  const options = ["audio/webm;codecs=opus", "audio/webm", "audio/mp4", "audio/ogg;codecs=opus"];
  return options.find((m) => window.MediaRecorder && MediaRecorder.isTypeSupported(m)) || "";
}
function extensionFor(mime) {
  if (mime.includes("mp4")) return "m4a";
  if (mime.includes("ogg")) return "ogg";
  return "webm";
}

function resetMicUI() {
  els.mic.classList.remove("recording");
  els.micIcon.innerHTML = "&#127908;";
  els.mic.setAttribute("aria-label", "Start recording");
}

function stopStream() {
  if (stream) stream.getTracks().forEach((t) => t.stop());
  stream = null;
}

function tooShort() {
  setStatus("Ready");
  showError("That recording was too short. Click the microphone, speak for a second or two, then click again to stop.");
}

async function startRecording() {
  clearError();
  stopSpeaking();
  if (!navigator.mediaDevices || !window.MediaRecorder) {
    showError("Your browser does not support audio recording. Use a recent Chrome, Edge, Firefox or Safari, or type your question.");
    return;
  }
  starting = true;
  stopRequested = false;
  setStatus("Starting microphone...");
  els.mic.classList.add("recording");
  try {
    stream = await navigator.mediaDevices.getUserMedia({ audio: true });
  } catch (err) {
    starting = false;
    resetMicUI();
    setStatus("Ready");
    showError("Microphone access was blocked. Allow the microphone for this site in your browser settings (it needs HTTPS or localhost), or type your question.");
    return;
  }
  starting = false;
  if (stopRequested) {          // the user clicked again before the microphone was ready: treat as cancel
    stopStream();
    resetMicUI();
    tooShort();
    return;
  }
  chunks = [];
  const mimeType = pickMimeType();
  recorder = new MediaRecorder(stream, mimeType ? { mimeType } : undefined);
  recorder.ondataavailable = (e) => { if (e.data.size > 0) chunks.push(e.data); };
  recorder.onstop = () => handleRecording(recorder.mimeType || mimeType || "audio/webm");
  recorder.start();
  recordStart = Date.now();
  els.micIcon.innerHTML = "&#9632;";
  els.mic.setAttribute("aria-label", "Stop recording");
  tick = setInterval(() => setStatus(`Recording... ${Math.floor((Date.now() - recordStart) / 1000)}s (click to stop)`), 250);
  recordTimer = setTimeout(stopRecording, MAX_RECORD_SECONDS * 1000);
}

function stopRecording() {
  clearTimeout(recordTimer);
  clearInterval(tick);
  lastDurationMs = Date.now() - recordStart;
  if (recorder && recorder.state !== "inactive") recorder.stop();
  stopStream();
  resetMicUI();
}

async function handleRecording(mimeType) {
  const blob = new Blob(chunks, { type: mimeType });
  if (blob.size < 1000 || lastDurationMs < MIN_RECORD_MS) {
    tooShort();
    return;
  }
  const form = new FormData();
  form.append("audio", blob, `speech.${extensionFor(mimeType)}`);
  form.append("asr_model", els.asr.value);
  form.append("llm_model", els.llm.value);
  form.append("use_rag", els.rag.checked);
  form.append("speak", els.speak.checked);
  form.append("tts_engine", els.tts.value);
  form.append("history", JSON.stringify(history));

  const userDiv = addMessage("user", "(listening...)");
  setBusy(true);
  setStatus("Transcribing and thinking...");
  try {
    const result = await api("/api/chat/voice", { method: "POST", body: form });
    handleResult(result, userDiv);
  } catch (err) {
    userDiv.remove();
    showError(err.message);
  } finally {
    setBusy(false);
    setStatus("Ready");
  }
}

// ---------------------------------------------------------------- text input
async function sendText() {
  const message = els.text.value.trim();
  if (!message || busy) return;
  clearError();
  stopSpeaking();
  els.text.value = "";
  const userDiv = addMessage("user", message);
  setBusy(true);
  setStatus("Thinking...");
  try {
    const result = await api("/api/chat/text", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ message, history, llm_model: els.llm.value, use_rag: els.rag.checked, speak: els.speak.checked, tts_engine: els.tts.value }),
    });
    handleResult(result, userDiv);
  } catch (err) {
    userDiv.remove();
    showError(err.message);
  } finally {
    setBusy(false);
    setStatus("Ready");
  }
}

// ---------------------------------------------------------------- notes panel
function renderNotes(notes) {
  els.notes.innerHTML = "";
  if (!notes.length) {
    const li = document.createElement("li");
    li.textContent = "No notes yet.";
    els.notes.appendChild(li);
    return;
  }
  notes.forEach((n) => {
    const li = document.createElement("li");
    const label = document.createElement("span");
    label.textContent = `${n.name} (${n.chunks})`;
    const del = document.createElement("button");
    del.textContent = "\u00d7";
    del.title = "Delete note";
    del.onclick = async () => {
      try { renderNotes((await api(`/api/notes/${encodeURIComponent(n.name)}`, { method: "DELETE" })).notes); }
      catch (err) { showError(err.message); }
    };
    li.append(label, del);
    els.notes.appendChild(li);
  });
}

async function uploadNote(file) {
  if (!file) return;
  clearError();
  const form = new FormData();
  form.append("file", file);
  try {
    setStatus("Indexing note...");
    renderNotes((await api("/api/notes", { method: "POST", body: form })).notes);
  } catch (err) {
    showError(err.message);
  } finally {
    setStatus("Ready");
    els.noteFile.value = "";
  }
}

// ---------------------------------------------------------------- init
async function init() {
  try {
    const cfg = await api("/api/config");
    cfg.asr_models.forEach((m) => els.asr.add(new Option(m, m, false, m === cfg.default_asr_model)));
    cfg.llm_models.forEach((m) => els.llm.add(new Option(m, m, false, m === cfg.default_llm_model)));
    const ttsLabels = { gtts: "Server voice (gTTS)", browser: "Browser voice (fastest)" };
    cfg.tts_engines.forEach((m) => els.tts.add(new Option(ttsLabels[m] || m, m, false, m === cfg.default_tts_engine)));
    if (!cfg.api_key_configured) showError("The server has no GROQ_API_KEY configured, so voice and chat will not work yet.");
    renderNotes((await api("/api/notes")).notes);
  } catch (err) {
    showError(err.message);
  }
}

els.mic.addEventListener("click", () => {
  if (busy) return;
  if (starting) { stopRequested = true; return; }   // second click while the mic is still opening
  if (recorder && recorder.state === "recording") stopRecording(); else startRecording();
});
els.send.addEventListener("click", sendText);
els.text.addEventListener("keydown", (e) => { if (e.key === "Enter") sendText(); });
els.clear.addEventListener("click", () => {
  history = [];
  stopSpeaking();
  els.chat.innerHTML = '<div class="empty">Conversation cleared. Press the microphone and ask a new question.</div>';
  clearError();
});
els.noteFile.addEventListener("change", (e) => uploadNote(e.target.files[0]));
// Example question buttons: fill the text box and send, so the whole pipeline can be demonstrated without a microphone.
els.chat.addEventListener("click", (e) => {
  if (e.target.classList.contains("example") && !busy) { els.text.value = e.target.textContent; sendText(); }
});
init();