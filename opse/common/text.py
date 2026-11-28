"""Small text helpers shared by the generator reward and the bank builder (from the original research code)."""
import re


def norm_text(t):
    """Token set of a text: lower-cased alphanumeric runs."""
    return set(re.findall(r"[a-z0-9]+", t.lower()))


def jaccard(a, b):
    """Jaccard similarity of two token sets (see norm_text)."""
    return len(a & b) / max(len(a | b), 1)


def strip_thinking(text: str) -> str:
    """Return the answer part of a response that may contain a thinking block.

    Text after the last </think> is kept; a block that never closed (budget ran out mid-thought) yields ""."""
    if "</think>" not in text:
        return "" if "<think>" in text else text
    return text.rsplit("</think>", 1)[1].strip()
