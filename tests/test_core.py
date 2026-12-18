"""Fast tests that need no model: configs, registry, router rules, VAD segmenter logic."""
from pathlib import Path

import numpy as np
import pytest

from translator.config import load_config
from translator.router import Router
from translator.stages.registry import BACKENDS
from translator.stages.vad_silero import FRAME, Segmenter

CONFIGS = sorted((Path(__file__).resolve().parents[1] / "configs").glob("*.yaml"))


@pytest.mark.parametrize("path", CONFIGS, ids=lambda p: p.stem)
def test_config_backends_exist(path):
    cfg = load_config(path)
    for stage in ("vad", "asr", "mt", "tts"):
        assert cfg[stage]["backend"] in BACKENDS[stage]


def make_router(rtt):
    r = Router({"max_local_duration_s": 6, "max_queue_depth": 2, "min_avg_logprob": -0.8, "max_rtt_ms": 300})
    r.rtt_ms = rtt
    return r


def test_router_rules():
    r = make_router(50)
    assert not r.pre_asr(3.0, 0)
    assert r.pre_asr(8.0, 0)          # long utterance
    assert r.pre_asr(3.0, 3)          # local backlog
    assert r.post_asr(-1.2)           # low confidence
    assert not r.post_asr(-0.3)


def test_router_never_offloads_without_network():
    for rtt in (None, 900):
        r = make_router(rtt)
        assert not r.pre_asr(30.0, 10)
        assert not r.post_asr(-5.0)


def test_segmenter_emits_one_utterance():
    seg = Segmenter(threshold=0.5, min_silence_ms=320, speech_pad_ms=0, clock=lambda: 1.0)
    frame = np.ones(FRAME, dtype=np.float32)
    probs = [0.0] * 5 + [0.9] * 20 + [0.0] * 15
    utts = [u for p in probs if (u := seg.push(frame, p)) is not None]
    assert len(utts) == 1
    n_frames = len(utts[0].audio) // FRAME
    assert 20 <= n_frames <= 21       # speech frames (+1 pre-pad frame), trailing silence dropped
    assert utts[0].t_vad_end == 1.0


def test_segmenter_max_length():
    seg = Segmenter(min_silence_ms=500, max_utterance_s=1.0)
    frame = np.ones(FRAME, dtype=np.float32)
    utts = [u for _ in range(100) if (u := seg.push(frame, 0.9)) is not None]
    assert len(utts) >= 2             # continuous speech is cut every max_utterance_s


def test_normalize_text():
    from translator.textnorm import normalize

    assert normalize("Hello, where's the station?", "en") == "hello where's the station"
    assert normalize("안녕하세요, 가장 가까운 지하철역이!", "ko") == "안녕하세요가장가까운지하철역이"
    # punctuation-only differences no longer count as ASR errors
    assert normalize("안녕하세요! 가장", "ko") == normalize("안녕하세요, 가장", "ko")


def test_speech_end_sample():
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "bench"))
    from run_bench import speech_end_sample

    audio = np.concatenate([np.full(16_000, 0.5, np.float32), np.zeros(8_000, np.float32)])
    assert abs(speech_end_sample(audio) - 16_000) <= 320
