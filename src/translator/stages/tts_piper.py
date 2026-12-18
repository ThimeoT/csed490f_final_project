"""TTS for EN and KO with Piper (OHF-Voice/piper1-gpl, `pip install piper-tts`).
Piper synthesises sentence by sentence, so the first chunk can be played before the end.

Piper runs its voice with ONNX Runtime. Its session is rebuilt here so that we control the number
of threads and can enable ORT profiling (per-operator breakdown, as in Lab 6 onnx_bench_profile.py).
"""
from __future__ import annotations

from typing import Iterator

import onnxruntime as ort

from translator.stages.base import TTS, AudioChunk

try:
    from piper_tts import PiperVoice   # piper-tts >= 1.9
except ImportError:                    # older releases
    from piper import PiperVoice


class PiperTTS(TTS):
    def __init__(self, cfg: dict, num_threads: int = 4, profile: bool = False):
        self.profile = profile
        self.voices = {}
        for lang, path in cfg["voices"].items():
            voice = PiperVoice.load(path)
            opts = ort.SessionOptions()
            opts.intra_op_num_threads = num_threads
            if profile:
                opts.enable_profiling = True
                opts.profile_file_prefix = f"ort_piper_{lang}"
            voice.session = ort.InferenceSession(path, opts, providers=["CPUExecutionProvider"])
            self.voices[lang] = voice

    def synthesize(self, text: str, lang: str) -> Iterator[AudioChunk]:
        if not text:
            return
        for chunk in self.voices[lang].synthesize(text):
            yield AudioChunk(chunk.audio_int16_bytes, chunk.sample_rate)

    def end_profiling(self) -> list[str]:
        """Stops ORT profiling and returns the JSON trace files (one per voice)."""
        return [v.session.end_profiling() for v in self.voices.values()] if self.profile else []
