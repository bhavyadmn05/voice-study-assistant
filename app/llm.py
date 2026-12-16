"""Stage 2 - LLM reasoning, optionally grounded in retrieved notes (RAG)."""
from . import config
from .groq_client import get_client

BASE_PROMPT = (
    "You are a friendly voice assistant that helps a student study neural networks and deep learning. "
    "Your answer will be read aloud, so reply in plain spoken English: at most two short sentences (three only if the question needs it), "
    "no markdown, no bullet points, no emojis, no URLs. "
    "If the question is too vague to answer (for example it says 'it' or 'them' with no context), "
    "ask one short clarifying question instead of guessing."
)

RAG_WITH_CONTEXT = (
    "Answer using ONLY the NOTES below. Mention the note name briefly, for example 'according to the "
    "backpropagation notes'. If the notes do not contain the answer, say so instead of inventing one.\n\nNOTES:\n{context}"
)

RAG_NO_CONTEXT = (
    "The student's notes contain nothing relevant to this question. Say clearly, in one sentence, that it is "
    "not in their notes. You may then add one short sentence of general knowledge, labelled as general knowledge."
)


def format_context(chunks: list[dict]) -> str:
    return "\n\n".join(f"[{c['source']}] {c['text']}" for c in chunks)


def build_messages(question: str, history: list[dict], chunks: list[dict], use_rag: bool) -> list[dict]:
    system = BASE_PROMPT
    if use_rag:
        system += "\n\n" + (RAG_WITH_CONTEXT.format(context=format_context(chunks)) if chunks else RAG_NO_CONTEXT)
    messages = [{"role": "system", "content": system}]
    for turn in history[-config.MAX_HISTORY_TURNS:]:
        messages.append({"role": turn["role"], "content": turn["content"]})
    messages.append({"role": "user", "content": question})
    return messages


def is_reasoning_model(model: str) -> bool:
    return "gpt-oss" in model


def _complete(messages: list[dict], model: str, max_tokens: int) -> str:
    kwargs = {"model": model, "messages": messages, "temperature": 0.3, "max_tokens": max_tokens}
    if is_reasoning_model(model) and config.LLM_REASONING_EFFORT:
        # extra_body works across SDK versions; keeps the hidden reasoning short so replies are fast.
        kwargs["extra_body"] = {"reasoning_effort": config.LLM_REASONING_EFFORT}
    response = get_client().chat.completions.create(**kwargs)
    return (response.choices[0].message.content or "").strip()


def generate(question: str, history: list[dict], model: str, chunks: list[dict], use_rag: bool) -> str:
    messages = build_messages(question, history, chunks, use_rag)
    answer = _complete(messages, model, config.LLM_MAX_TOKENS)
    if not answer:  # a reasoning model can spend the whole budget thinking: retry once with more room
        answer = _complete(messages, model, config.LLM_MAX_TOKENS * 2)
    return answer or "Sorry, I could not produce an answer this time. Please try asking again."
