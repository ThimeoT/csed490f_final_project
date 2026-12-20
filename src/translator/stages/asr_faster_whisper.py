"""S1 ASR: faster-whisper (CTranslate2), INT8 weights, greedy decoding by default.

The encoder and the decoder are called separately (see whisper_ct2.py) so that their latencies are measured
apart, as in S0 (asr_hf.py) and S2 (asr_hailo.py): S1's encoder time is the reference for the NPU speed-up.
Decoding is a single pass with beam_size candidates (no temperature fallback), i.e. pure greedy for B = 1;
loops are prevented by the length cap and the n-gram rule shared with S0 (base.py).
"""
from __future__ import annotations

import time

import numpy as np

from translator.stages.base import ASR, ASRResult
from translator.stages.whisper_ct2 import CT2WhisperDecoder, log_mel


class FasterWhisperASR(ASR):
    def __init__(self, cfg: dict, num_threads: int = 4):
        from faster_whisper import WhisperModel

        self.model = WhisperModel(cfg["model"], device=cfg.get("device", "cpu"),
                                  compute_type=cfg.get("compute_type", "int8"),
                                  cpu_threads=num_threads)
        self.decoder = CT2WhisperDecoder(self.model, cfg.get("beam_size", 1))

    def transcribe(self, audio: np.ndarray, lang: str | None = None) -> ASRResult:
        t0 = time.perf_counter()
        enc = self.model.encode(log_mel(self.model, audio))   # log-mel front-end counted with the encoder
        t1 = time.perf_counter()
        text, detected, avg_lp, n_tok = self.decoder(enc, lang, len(audio) / 16_000)
        t2 = time.perf_counter()
        return ASRResult(text, detected, avg_lp, encoder_s=t1 - t0, decoder_s=t2 - t1, n_tokens=n_tok)
