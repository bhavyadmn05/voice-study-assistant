"""One lazily-created Groq client shared by the ASR and LLM modules."""
from groq import Groq

from . import config

_client: Groq | None = None


def get_client() -> Groq:
    global _client
    if not config.GROQ_API_KEY:
        raise RuntimeError("GROQ_API_KEY is not set. Add it to .env or the host's environment settings.")
    if _client is None:
        _client = Groq(api_key=config.GROQ_API_KEY, timeout=60.0, max_retries=1)
    return _client
