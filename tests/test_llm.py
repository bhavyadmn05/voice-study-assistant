"""Offline tests for prompt building and the reasoning-model handling (no API key, no network)."""
from types import SimpleNamespace

from app import config, llm, tts


def fake_client(replies, seen):
    """A stand-in Groq client that returns the queued replies and records the call arguments."""
    def create(**kwargs):
        seen.append(kwargs)
        text = replies.pop(0)
        return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=text))])
    return SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))


def with_fake_client(replies, fn):
    seen = []
    original = llm.get_client
    llm.get_client = lambda: fake_client(replies, seen)
    try:
        return fn(), seen
    finally:
        llm.get_client = original


def test_rag_prompts():
    chunk = [{"source": "cnn.md", "text": "Max pooling keeps the largest value.", "score": 0.3}]
    with_ctx = llm.build_messages("What is pooling?", [], chunk, True)[0]["content"]
    assert "NOTES" in with_ctx and "[cnn.md]" in with_ctx
    no_ctx = llm.build_messages("Who teaches this?", [], [], True)[0]["content"]
    assert "not in their notes" in no_ctx and "NOTES:" not in no_ctx
    plain = llm.build_messages("hello", [], [], False)[0]["content"]
    assert "NOTES" not in plain and "not in their notes" not in plain


def test_history_is_trimmed():
    history = [{"role": "user" if i % 2 == 0 else "assistant", "content": f"m{i}"} for i in range(20)]
    messages = llm.build_messages("q", history, [], False)
    assert len(messages) == 1 + config.MAX_HISTORY_TURNS + 1
    assert messages[-1] == {"role": "user", "content": "q"}


def test_gpt_oss_gets_reasoning_effort_and_other_models_do_not():
    _, seen = with_fake_client(["ok"], lambda: llm.generate("q", [], "openai/gpt-oss-20b", [], False))
    assert seen[0]["extra_body"] == {"reasoning_effort": config.LLM_REASONING_EFFORT}
    _, seen = with_fake_client(["ok"], lambda: llm.generate("q", [], "some-other-model", [], False))
    assert "extra_body" not in seen[0]


def test_empty_answer_retries_with_bigger_budget():
    answer, seen = with_fake_client(["", "Second try works."], lambda: llm.generate("q", [], "openai/gpt-oss-20b", [], False))
    assert answer == "Second try works."
    assert seen[1]["max_tokens"] == config.LLM_MAX_TOKENS * 2


def test_persistent_empty_answer_returns_friendly_fallback():
    answer, _ = with_fake_client(["", ""], lambda: llm.generate("q", [], "openai/gpt-oss-20b", [], False))
    assert "could not produce an answer" in answer


def test_tts_cleaning_removes_markdown_and_urls():
    assert tts.clean_for_speech("**Hello** _there_! See https://x.com now `code`") == "Hello there! See now code"
