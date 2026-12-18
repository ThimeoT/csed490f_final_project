"""End-to-end smoke test without microphone or dataset: Piper speaks a sentence, which goes through
VAD -> ASR -> MT -> TTS of the given config. Prints the transcript, the translation and the latencies.

    python scripts/smoke_e2e.py configs/s1_int8.yaml
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.stdout.reconfigure(encoding="utf-8")

from translator.config import load_config  # noqa: E402
from translator.pipeline import Pipeline  # noqa: E402
from translator.stages.registry import build  # noqa: E402

SENTENCES = {"en": "Hello, where is the nearest subway station?",
             "ko": "안녕하세요, 가장 가까운 지하철역이 어디에 있나요?"}


def to_16k(pcm16: bytes, sr: int) -> np.ndarray:
    x = np.frombuffer(pcm16, dtype=np.int16).astype(np.float32) / 32768
    t = np.arange(0, len(x) / sr, 1 / 16_000)
    return np.interp(t, np.arange(len(x)) / sr, x).astype(np.float32)


def main() -> None:
    cfg = load_config(sys.argv[1] if len(sys.argv) > 1 else ROOT / "configs" / "s1_int8.yaml")
    records = []
    pipe = Pipeline(cfg, emit=lambda e, p: None, on_record=records.append)
    pipe.warmup()
    vad = build("vad", cfg["vad"])
    for lang, text in SENTENCES.items():
        chunks = list(pipe.tts.synthesize(text, lang))
        audio = np.concatenate([to_16k(c.pcm16, c.sample_rate) for c in chunks] + [np.zeros(16_000, np.float32)])
        for utt in vad.feed(audio):
            r = pipe.process(utt)
            print(f"[{r.src_lang}->{r.tgt_lang}] {r.duration_s:.1f}s | ASR: {r.asr_text}\n    MT: {r.mt_text}")
            print(f"    asr {r.t_asr_end - r.t_asr_start:.2f}s  mt {r.t_mt_end - r.t_asr_end:.2f}s  "
                  f"first audio {r.t_first_audio - r.t_vad_end:.2f}s after end of speech")
    assert len(records) >= 2, "VAD did not cut both sentences"


if __name__ == "__main__":
    main()
