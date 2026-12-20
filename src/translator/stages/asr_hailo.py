"""S2 ASR: Whisper encoder on the Hailo-8L NPU, KV-cached decoder on the Pi CPU.

    log-mel (CPU, chunk_s seconds) -> encoder HEF (Hailo-8L) -> CTranslate2 INT8 greedy decoder (CPU)

The NPU part uses the same HailoRT Python API as Lab 6 (npu_bench.py):
HEF -> VDevice -> configure(PCIe) -> activate -> Input/Output VStreams in FLOAT32.
Here one utterance = one encoder call, so the synchronous `InferVStreams` of the same API is used
instead of Lab 6's send/recv processes (which maximise FPS over a stream of images).

The decoder is the one of S1 (faster-whisper / CTranslate2, `whisper_ct2.py`), fed with the Hailo encoder
output: only the encoder changes between S1 and S2. CTranslate2 accepts the shorter encoder output of a
fixed-size Hailo encoder (chunk_s = 10 s -> 500 frames instead of 1500; checked on the laptop).

To confirm in P1 with the real HEF (hailo-ai/hailo-apps "speech_recognition" ships tiny/base encoders
for Hailo-8L): its input length (`chunk_s`) and layout. `_to_hef_layout` handles the two usual layouts,
[n_mels, frames] and its transpose (with or without a singleton axis); the shapes are printed at load time.
"""
from __future__ import annotations

import time

import numpy as np

from translator.stages.base import ASR, ASRResult
from translator.stages.whisper_ct2 import CT2WhisperDecoder, log_mel


class HailoEncoder:
    """Whisper encoder compiled to a HEF, run on the Hailo-8L (API of Lab 6)."""

    def __init__(self, hef_path: str):
        from hailo_platform import (HEF, ConfigureParams, FormatType, HailoStreamInterface,
                                    InferVStreams, InputVStreamParams, OutputVStreamParams, VDevice)

        self._InferVStreams = InferVStreams
        self.hef = HEF(hef_path)
        self.target = VDevice()
        params = ConfigureParams.create_from_hef(self.hef, interface=HailoStreamInterface.PCIe)
        self.network_group = self.target.configure(self.hef, params)[0]
        self.ng_params = self.network_group.create_params()
        self.in_params = InputVStreamParams.make_from_network_group(
            self.network_group, quantized=False, format_type=FormatType.FLOAT32)
        self.out_params = OutputVStreamParams.make_from_network_group(
            self.network_group, quantized=False, format_type=FormatType.FLOAT32)
        self.input_info = self.hef.get_input_vstream_infos()[0]
        self.output_info = self.hef.get_output_vstream_infos()[0]
        self.input_shape = tuple(self.input_info.shape)
        print(f"Hailo encoder: input {self.input_info.name} {self.input_info.shape}, "
              f"output {self.output_info.name} {self.output_info.shape}")
        self._activation = self.network_group.activate(self.ng_params)
        self._activation.__enter__()   # keep the network active for the whole session

    def __call__(self, x: np.ndarray) -> np.ndarray:
        """x: input already in the HEF input shape (without batch dim)."""
        with self._InferVStreams(self.network_group, self.in_params, self.out_params) as pipe:
            out = pipe.infer({self.input_info.name: np.expand_dims(x, 0).astype(np.float32)})
        return out[self.output_info.name]

    def close(self) -> None:
        self._activation.__exit__(None, None, None)
        self.target.release()


def _to_hef_layout(mel: np.ndarray, shape: tuple[int, ...]) -> np.ndarray:
    """mel [n_mels, frames] -> HEF input shape (without batch): [n_mels, frames] or [frames, n_mels],
    possibly with a singleton axis (e.g. NHWC [1, frames, n_mels])."""
    if int(np.prod(shape)) != mel.size:
        raise ValueError(f"HEF input {shape} does not hold a {mel.shape} log-mel: set asr.chunk_s accordingly")
    dims = [d for d in shape if d != 1]
    x = mel if dims == list(mel.shape) else mel.T
    return x.reshape(shape)


class HailoWhisperASR(ASR):
    def __init__(self, cfg: dict, num_threads: int = 4):
        try:
            import hailo_platform  # noqa: F401  (python3-hailort 4.20, installed in Lab 6)
        except ImportError as e:
            raise RuntimeError("HailoRT not found: this backend only runs on the Pi 5 + Hailo-8L "
                               "(venv created with --system-site-packages, numpy<2)") from e
        from faster_whisper import WhisperModel

        self.encoder = HailoEncoder(cfg["encoder_hef"])
        self.n_frames = int(cfg.get("chunk_s", 10) * 100)   # 100 log-mel frames per second
        # CPU side: same faster-whisper model as S1 (log-mel front-end, tokenizer, INT8 decoder)
        self.model = WhisperModel(cfg["model"], device="cpu", compute_type=cfg.get("compute_type", "int8"),
                                  cpu_threads=num_threads)
        self.decoder = CT2WhisperDecoder(self.model, cfg.get("beam_size", 1))

    def transcribe(self, audio: np.ndarray, lang: str | None = None) -> ASRResult:
        """Utterances longer than chunk_s (VAD allows up to max_utterance_s) are cut into chunk_s windows,
        each encoded on the NPU and decoded on the CPU; the language of the first window is kept."""
        win = self.n_frames * 160                          # samples per window (hop of 160 samples)
        texts, lps, n_tok, enc_s, dec_s = [], [], 0, 0.0, 0.0
        for start in range(0, max(len(audio), 1), win):
            t0 = time.perf_counter()
            mel = log_mel(self.model, audio[start:start + win], self.n_frames)
            enc = self.encoder(_to_hef_layout(mel, self.encoder.input_shape))
            enc = enc.reshape(1, -1, enc.shape[-1])        # -> [1, frames, d_model] for CTranslate2
            t1 = time.perf_counter()
            text, lang, lp, n = self.decoder(enc, lang, min(len(audio) - start, win) / 16_000)
            dec_s += time.perf_counter() - t1
            enc_s += t1 - t0
            texts.append(text)
            n_tok += n
            if lp is not None:
                lps.append(lp)
        avg_lp = float(np.mean(lps)) if lps else None
        return ASRResult(" ".join(t for t in texts if t), lang, avg_lp,
                         encoder_s=enc_s, decoder_s=dec_s, n_tokens=n_tok)
