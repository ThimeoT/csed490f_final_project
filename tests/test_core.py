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


def test_segmenter_flush_closes_the_last_utterance():
    seg = Segmenter(threshold=0.5, min_silence_ms=500, speech_pad_ms=0)
    frame = np.ones(FRAME, dtype=np.float32)
    assert all(seg.push(frame, 0.9) is None for _ in range(10))   # stream ends during speech
    utt = seg.flush()
    assert utt is not None and len(utt.audio) == 10 * FRAME
    assert seg.flush() is None                                     # nothing left


def test_bench_overrides():
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "bench"))
    from run_bench import apply_overrides

    cfg = {"asr": {"beam_size": 1, "compute_type": "int8"}}
    apply_overrides(cfg, ["asr.beam_size=5", "asr.compute_type=float32", "pipeline.mode=async"])
    assert cfg == {"asr": {"beam_size": 5, "compute_type": "float32"}, "pipeline": {"mode": "async"}}


def test_hailo_input_layout():
    from translator.stages.asr_hailo import _to_hef_layout

    mel = np.arange(80 * 1000, dtype=np.float32).reshape(80, 1000)
    assert np.array_equal(_to_hef_layout(mel, (80, 1000)), mel)
    assert np.array_equal(_to_hef_layout(mel, (1, 1000, 80))[0], mel.T)     # NHWC, frames x mels
    with pytest.raises(ValueError):
        _to_hef_layout(mel, (80, 500))                                     # wrong chunk_s


MODELS = Path(__file__).resolve().parents[1] / "models"
SILERO, VOICE = MODELS / "silero" / "silero_vad.onnx", MODELS / "piper" / "en_US-lessac-medium.onnx"


@pytest.mark.skipif(not (SILERO.exists() and VOICE.exists()), reason="silero / piper models not downloaded")
def test_silero_vad_cuts_speech_and_reports_its_compute_time():
    from translator.stages.tts_piper import PiperTTS
    from translator.stages.vad_silero import SileroVAD

    chunks = list(PiperTTS({"voices": {"en": str(VOICE)}}).synthesize("Where is the station?", "en"))
    x = np.frombuffer(b"".join(c.pcm16 for c in chunks), np.int16).astype(np.float32) / 32768
    sr = chunks[0].sample_rate
    speech = np.interp(np.arange(0, len(x) / sr, 1 / 16_000), np.arange(len(x)) / sr, x).astype(np.float32)
    vad = SileroVAD({"model": str(SILERO), "min_silence_ms": 500})
    utts = vad.feed(np.concatenate([np.zeros(8_000, np.float32), speech])) + vad.flush()
    assert len(utts) == 1
    assert utts[0].vad_frames > 0 and utts[0].vad_s > 0


def test_hailo_split_points_cut_at_silence():
    from translator.stages.asr_hailo import split_points
    sr, win = 16_000, 80_000                               # 5 s windows
    audio = np.random.default_rng(0).normal(0, 0.3, 12 * sr).astype(np.float32)
    audio[int(4.2 * sr):int(4.4 * sr)] = 0                 # a pause just before the 5 s boundary
    pts = split_points(audio, win)
    assert pts[0] == 0 and pts[-1] == len(audio)
    assert int(4.2 * sr) <= pts[1] <= int(4.4 * sr)        # first cut inside the pause
    assert all(b - a <= win for a, b in zip(pts[:-1], pts[1:]))
    assert split_points(audio[:3 * sr], win) == [0, 3 * sr]
