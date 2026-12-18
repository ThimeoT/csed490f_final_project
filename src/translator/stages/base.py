"""Stage interfaces. Each condition picks one implementation per stage (see registry.py)."""
from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Iterator

import numpy as np

LANGS = ("en", "ko")
NLLB_CODES = {"en": "eng_Latn", "ko": "kor_Hang"}


def other_lang(lang: str) -> str:
    return "ko" if lang == "en" else "en"


@dataclass
class ASRResult:
    text: str
    lang: str                       # detected or forced source language ("en" | "ko")
    avg_logprob: float | None = None  # token confidence, used by the S3 router
    encoder_s: float | None = None
    decoder_s: float | None = None
    n_tokens: int | None = None       # generated tokens -> decoder tokens/s


@dataclass
class AudioChunk:
    pcm16: bytes                    # int16 little-endian mono
    sample_rate: int


class ASR(ABC):
    @abstractmethod
    def transcribe(self, audio: np.ndarray, lang: str | None = None) -> ASRResult:
        """audio: float32 16 kHz mono. lang=None -> automatic language detection."""

    def warmup(self) -> None:
        self.transcribe(np.zeros(16_000, dtype=np.float32), "en")


class MT(ABC):
    last_n_tokens: int | None = None  # generated tokens of the last call -> MT tokens/s

    @abstractmethod
    def translate(self, text: str, src: str, tgt: str) -> str: ...

    def warmup(self) -> None:
        self.translate("Hello.", "en", "ko")


class TTS(ABC):
    @abstractmethod
    def synthesize(self, text: str, lang: str) -> Iterator[AudioChunk]:
        """Yields audio chunks (one per sentence for Piper) so the first one can be played early."""

    def warmup(self) -> None:
        for lang in LANGS:
            for _ in self.synthesize("ok" if lang == "en" else "네", lang):
                pass
