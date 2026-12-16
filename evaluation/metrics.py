"""Small, dependency-free metrics used by the evaluation scripts and unit tests."""
import re


def normalise(text: str) -> list[str]:
    text = text.lower().replace("-", " ")
    text = re.sub(r"[^a-z0-9' ]+", " ", text)
    return text.split()


def word_error_rate(reference: str, hypothesis: str) -> float:
    """WER = (substitutions + deletions + insertions) / number of reference words."""
    ref, hyp = normalise(reference), normalise(hypothesis)
    if not ref:
        return 0.0 if not hyp else 1.0
    previous = list(range(len(hyp) + 1))
    for i, r in enumerate(ref, start=1):
        current = [i] + [0] * len(hyp)
        for j, h in enumerate(hyp, start=1):
            cost = 0 if r == h else 1
            current[j] = min(previous[j] + 1, current[j - 1] + 1, previous[j - 1] + cost)
        previous = current
    return previous[-1] / len(ref)


def keyword_score(answer: str, keywords: list[str]) -> float:
    """Fraction of expected keywords that appear in the answer (a rough proxy for correctness)."""
    if not keywords:
        return 0.0
    lowered = answer.lower()
    return sum(1 for k in keywords if k.lower() in lowered) / len(keywords)


ABSTAIN_PHRASES = (
    "not in your notes", "not in the notes", "isn't in your notes", "is not in your notes",
    "not mentioned", "doesn't mention", "does not mention", "don't mention", "do not mention",
    "no information", "nothing relevant", "couldn't find", "could not find", "don't see", "do not see",
    "not seeing", "not covered", "not in my notes",
    "don't cover", "do not cover", "doesn't cover", "does not cover",
    "don't specify", "do not specify", "doesn't specify", "does not specify", "not specify",
    "don't provide", "do not provide", "doesn't provide", "does not provide", "not provide",
    "don't contain", "do not contain", "doesn't contain", "does not contain",
)
CLARIFY_PHRASES = ("do you mean", "which one", "could you clarify", "can you clarify", "what do you mean", "are you asking", "what are you referring", "more context", "specify")


def abstained(answer: str) -> bool:
    # Models often write curly apostrophes (don’t); normalise them so the phrase list matches.
    lowered = answer.lower().replace("\u2019", "'")
    return any(p in lowered for p in ABSTAIN_PHRASES)


def asked_clarification(answer: str) -> bool:
    """Heuristic: the assistant asked a question back or used a clarification phrase."""
    lowered = answer.lower()
    return "?" in answer or any(p in lowered for p in CLARIFY_PHRASES)
