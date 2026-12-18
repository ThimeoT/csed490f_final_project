"""Text normalisation applied to BOTH the hypothesis and the reference before WER / CER.

Without it, punctuation and casing differences ("," vs "!", "Hello" vs "hello") count as recognition
errors although the ASR heard the words correctly, and they inflate the scores differently from one
model to another (Whisper-large punctuates more than Whisper-tiny, for example).
"""
from __future__ import annotations

import re
import unicodedata

_SPACES = re.compile(r"\s+")


def normalize(text: str, lang: str) -> str:
    """Lowercase, remove punctuation and symbols, collapse spaces.
    Korean: also remove spaces, because spacing (띄어쓰기) is inconsistent and the CER counts syllables."""
    text = unicodedata.normalize("NFKC", text).lower()
    # replace every punctuation (P*) / symbol (S*) character by a space; apostrophes inside words are kept
    text = "".join(" " if unicodedata.category(c)[0] in "PS" and c != "'" else c for c in text)
    text = _SPACES.sub(" ", text).strip()
    if lang == "ko":
        text = text.replace(" ", "")
    return text
