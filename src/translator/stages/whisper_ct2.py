"""Whisper split into encoder and decoder with faster-whisper / CTranslate2.

The proposal asks for the ASR latency split into encoder vs decoder (Table 2). `WhisperModel.transcribe()`
hides that split, so the two halves are called directly:

    log-mel (CPU) -> encoder (CPU in S1, Hailo-8L in S2) -> KV-cached greedy decoder (CPU, CTranslate2)

`CT2WhisperDecoder` is shared by S1 and S2: the decoder is the same INT8 CTranslate2 decoder in both
conditions, only the encoder moves to the NPU. CTranslate2 accepts an encoder output of any length
(e.g. 500 frames for a 10 s Hailo encoder instead of 1500 frames for 30 s).
"""
from __future__ import annotations

import numpy as np

from translator.stages.base import NO_REPEAT_NGRAM, asr_max_tokens

LANGS = ("en", "ko")


class CT2WhisperDecoder:
    def __init__(self, model, beam_size: int = 1):
        """model: faster_whisper.WhisperModel (provides the CTranslate2 decoder and the tokenizer)."""
        from faster_whisper.tokenizer import Tokenizer

        self.model = model
        self.beam = beam_size
        self._tok = {lang: Tokenizer(model.hf_tokenizer, model.model.is_multilingual,
                                     task="transcribe", language=lang) for lang in LANGS}

    def detect_language(self, enc) -> str:
        """Most probable language among EN / KO (the translator only handles these two)."""
        probs = dict(self.model.model.detect_language(enc)[0])
        return max(LANGS, key=lambda lang: probs.get(f"<|{lang}|>", 0.0))

    def __call__(self, enc, lang: str | None = None, duration_s: float = 30.0) -> tuple[str, str, float, int]:
        """enc: encoder output (ctranslate2.StorageView or float32 array [1, frames, d_model]);
        duration_s: seconds of speech it encodes (caps the output length).
        Returns (text, language, average token log-prob, number of generated tokens)."""
        import ctranslate2

        if isinstance(enc, np.ndarray):
            enc = ctranslate2.StorageView.from_array(np.ascontiguousarray(enc, dtype=np.float32))
        lang = lang or self.detect_language(enc)
        tok = self._tok[lang]
        prompt = list(tok.sot_sequence) + [tok.no_timestamps]
        res = self.model.model.generate(enc, [prompt], beam_size=self.beam,
                                        max_length=len(prompt) + asr_max_tokens(duration_s),
                                        no_repeat_ngram_size=NO_REPEAT_NGRAM,
                                        return_scores=True, suppress_blank=True, suppress_tokens=[-1])[0]
        ids = res.sequences_ids[0]
        # same recovery of the average log-prob as faster-whisper (length_penalty = 1)
        avg_lp = float(res.scores[0] * len(ids) / (len(ids) + 1)) if res.scores else None
        return tok.decode(ids).strip(), lang, avg_lp, len(ids)


def log_mel(model, audio: np.ndarray, n_frames: int = 3000) -> np.ndarray:
    """Log-mel spectrogram [n_mels, n_frames] (100 frames per second), padded / trimmed to n_frames."""
    from faster_whisper.audio import pad_or_trim

    feats = model.feature_extractor(audio)[:, :-1]
    return pad_or_trim(feats, n_frames)
