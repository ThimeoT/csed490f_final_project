"""S1 ASR: faster-whisper (CTranslate2), INT8 weights, greedy decoding by default."""
from __future__ import annotations

import numpy as np

from translator.stages.base import ASR, ASRResult


class FasterWhisperASR(ASR):
    def __init__(self, cfg: dict, num_threads: int = 4):
        from faster_whisper import WhisperModel

        self.model = WhisperModel(cfg["model"], device=cfg.get("device", "cpu"),
                                  compute_type=cfg.get("compute_type", "int8"),
                                  cpu_threads=num_threads)
        self.beam = cfg.get("beam_size", 1)

    def transcribe(self, audio: np.ndarray, lang: str | None = None) -> ASRResult:
        segments, info = self.model.transcribe(
            audio, language=lang, beam_size=self.beam, vad_filter=False,
            without_timestamps=True, condition_on_previous_text=False)
        segments = list(segments)  # generator: decoding happens here
        text = " ".join(s.text.strip() for s in segments).strip()
        avg_lp = float(np.mean([s.avg_logprob for s in segments])) if segments else None
        detected = lang or (info.language if info.language in ("en", "ko") else "en")
        n_tok = sum(len(s.tokens) for s in segments)
        return ASRResult(text, detected, avg_lp, n_tokens=n_tok)
