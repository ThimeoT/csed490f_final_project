"""Silero VAD v5 (ONNX, no torch) + a streaming segmenter that emits complete utterances.

The segmenter is a hysteresis state machine on per-frame speech probabilities:
speech starts when p >= threshold, and the utterance is closed ("end of speech",
which starts the end-to-end latency clock) after `min_silence_ms` of p < threshold - 0.15.
"""
from __future__ import annotations

import itertools
import time
from typing import Callable

import numpy as np

from translator.records import Utterance

SR = 16_000
FRAME = 512      # samples per frame at 16 kHz (32 ms), imposed by Silero v5
CONTEXT = 64     # samples of the previous frame prepended to each input (Silero v5)


class SileroModel:
    """Minimal ONNX Runtime wrapper of silero_vad.onnx (v5)."""

    def __init__(self, path: str, num_threads: int = 1):
        import onnxruntime as ort

        opts = ort.SessionOptions()
        opts.intra_op_num_threads = num_threads
        opts.inter_op_num_threads = 1
        self.sess = ort.InferenceSession(path, opts, providers=["CPUExecutionProvider"])
        self.reset()

    def reset(self) -> None:
        self._state = np.zeros((2, 1, 128), dtype=np.float32)
        self._context = np.zeros((1, CONTEXT), dtype=np.float32)

    def __call__(self, frame: np.ndarray) -> float:
        x = np.concatenate([self._context, frame.reshape(1, FRAME).astype(np.float32)], axis=1)
        out, self._state = self.sess.run(
            None, {"input": x, "state": self._state, "sr": np.array(SR, dtype=np.int64)}
        )
        self._context = x[:, -CONTEXT:]
        return float(out[0, 0])


class Segmenter:
    """Turns a stream of (frame, speech probability) into complete utterances."""

    def __init__(self, threshold=0.5, min_silence_ms=500, speech_pad_ms=100, max_utterance_s=20.0,
                 clock: Callable[[], float] = time.perf_counter):
        self.on, self.off = threshold, threshold - 0.15
        self.min_silence_frames = max(1, int(min_silence_ms / 1000 * SR / FRAME))
        self.pad_frames = int(speech_pad_ms / 1000 * SR / FRAME)
        self.max_frames = int(max_utterance_s * SR / FRAME)
        self.clock = clock
        self._ids = itertools.count()
        self._history: list[np.ndarray] = []   # last frames before speech (pre-padding)
        self._buf: list[np.ndarray] = []
        self._in_speech = False
        self._silence = 0

    def push(self, frame: np.ndarray, prob: float) -> Utterance | None:
        if not self._in_speech:
            self._history = (self._history + [frame])[-(self.pad_frames + 1):]
            if prob >= self.on:
                self._in_speech, self._silence = True, 0
                self._buf = list(self._history)
            return None

        self._buf.append(frame)
        self._silence = self._silence + 1 if prob < self.off else 0
        if self._silence >= self.min_silence_frames or len(self._buf) >= self.max_frames:
            # keep `pad` frames of trailing silence, drop the rest
            keep = len(self._buf) - max(0, self._silence - self.pad_frames)
            return self._close(keep)
        return None

    def _close(self, keep: int) -> Utterance:
        audio = np.concatenate(self._buf[:keep]).astype(np.float32)
        self._in_speech, self._buf, self._history, self._silence = False, [], [], 0
        return Utterance(uid=f"u{next(self._ids)}", audio=audio, t_vad_end=self.clock())

    def flush(self) -> Utterance | None:
        """End of the stream: closes the utterance in progress, if any (else it would be lost)."""
        if not self._in_speech or not self._buf:
            return None
        return self._close(len(self._buf) - max(0, self._silence - self.pad_frames))


class SileroVAD:
    """Streaming VAD: feed arbitrary-length float32 chunks, get finished utterances."""

    def __init__(self, cfg: dict, num_threads: int = 1):
        self.model = SileroModel(cfg["model"], num_threads)
        self.seg = Segmenter(cfg.get("threshold", 0.5), cfg.get("min_silence_ms", 500),
                             cfg.get("speech_pad_ms", 100), cfg.get("max_utterance_s", 20))
        self._rest = np.zeros(0, dtype=np.float32)
        # VAD compute time since the last closed utterance (per-stage latency of Table 2)
        self._vad_s, self._vad_frames = 0.0, 0

    def feed(self, audio: np.ndarray) -> list[Utterance]:
        audio = np.concatenate([self._rest, audio.astype(np.float32)])
        n = len(audio) // FRAME * FRAME
        self._rest = audio[n:]
        out = []
        for i in range(0, n, FRAME):
            frame = audio[i:i + FRAME]
            t0 = time.perf_counter()
            prob = self.model(frame)
            self._vad_s += time.perf_counter() - t0
            self._vad_frames += 1
            utt = self.seg.push(frame, prob)
            if utt is not None:
                out.append(self._stamp(utt))
        return out

    def flush(self) -> list[Utterance]:
        utt = self.seg.flush()
        return [] if utt is None else [self._stamp(utt)]

    def _stamp(self, utt: Utterance) -> Utterance:
        """Attaches the VAD compute time of the frames processed for this utterance."""
        utt.vad_s, utt.vad_frames = self._vad_s, self._vad_frames
        self._vad_s, self._vad_frames = 0.0, 0
        return utt
