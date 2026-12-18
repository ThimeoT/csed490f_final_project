"""Per-utterance measurement record, written as one JSON line per utterance.

All `t_*` fields are absolute times from time.perf_counter() (seconds);
latencies are computed in bench/analyze.py relative to t_vad_end (= end of speech).
"""
from __future__ import annotations

import json
import threading
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np


@dataclass
class Utterance:
    """A complete utterance cut by the VAD."""
    uid: str
    audio: np.ndarray            # float32, 16 kHz mono
    t_vad_end: float             # perf_counter() when the VAD closed the utterance
    meta: dict = field(default_factory=dict)  # e.g. FLEURS id + references in benchmarks

    @property
    def duration_s(self) -> float:
        return len(self.audio) / 16_000


@dataclass
class UtteranceRecord:
    uid: str
    config: str
    duration_s: float
    route: str = "edge"          # edge (Raspberry Pi) | cloud (Vast.ai RTX 4090)
    route_reason: str | None = None  # why it was offloaded: long_utterance | edge_backlog | low_asr_confidence
    src_lang: str | None = None
    tgt_lang: str | None = None
    asr_text: str = ""
    mt_text: str = ""
    asr_avg_logprob: float | None = None
    # absolute timestamps
    t_vad_end: float = 0.0
    t_asr_start: float = 0.0
    t_asr_end: float = 0.0
    t_mt_end: float = 0.0        # = first translated caption sent
    t_first_audio: float = 0.0   # first playable TTS chunk
    t_tts_end: float = 0.0
    # stage-internal durations (s), filled when the backend can measure them
    asr_encoder_s: float | None = None
    asr_decoder_s: float | None = None
    asr_tokens: int | None = None    # generated tokens -> decoder tokens/s (Lab 7/8 metric)
    mt_tokens: int | None = None
    net_rtt_ms: float | None = None
    queue_depth: int = 0
    meta: dict = field(default_factory=dict)


class RecordWriter:
    """Thread-safe JSONL writer."""

    def __init__(self, path: str | Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._f = self.path.open("a", encoding="utf-8")
        self._lock = threading.Lock()

    def write(self, rec: UtteranceRecord) -> None:
        with self._lock:
            self._f.write(json.dumps(asdict(rec), ensure_ascii=False) + "\n")
            self._f.flush()

    def close(self) -> None:
        self._f.close()
