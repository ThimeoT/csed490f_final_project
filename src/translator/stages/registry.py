"""Backend name (YAML `backend:` field) -> class, imported lazily so that a condition
only needs the dependencies of the backends it uses (no torch on the Pi for S1+)."""
from __future__ import annotations

import importlib

BACKENDS = {
    "asr": {
        "hf_whisper": "translator.stages.asr_hf:HFWhisperASR",
        "faster_whisper": "translator.stages.asr_faster_whisper:FasterWhisperASR",
        "hailo_whisper": "translator.stages.asr_hailo:HailoWhisperASR",
        "cloud": "translator.stages.cloud:CloudASR",
    },
    "mt": {
        "hf_nllb": "translator.stages.mt_hf:HFNLLBMT",
        "ct2_nllb": "translator.stages.mt_ct2:CT2NLLBMT",
        "cloud": "translator.stages.cloud:CloudMT",
    },
    "tts": {
        "piper": "translator.stages.tts_piper:PiperTTS",
    },
    "vad": {
        "silero": "translator.stages.vad_silero:SileroVAD",
    },
}


def build(stage: str, cfg: dict, **extra):
    backend = cfg["backend"]
    try:
        target = BACKENDS[stage][backend]
    except KeyError:
        raise ValueError(f"unknown {stage} backend '{backend}', choices: {list(BACKENDS[stage])}")
    module, cls = target.split(":")
    return getattr(importlib.import_module(module), cls)(cfg, **extra)
