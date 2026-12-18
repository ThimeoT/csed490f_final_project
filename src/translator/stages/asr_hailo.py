"""S2 ASR: Whisper encoder on the Hailo-8L NPU, KV-cached decoder on the Pi CPU.

The NPU part uses the same HailoRT Python API as Lab 6 (npu_bench.py):
HEF -> VDevice -> configure(PCIe) -> activate -> Input/Output VStreams in FLOAT32.
Here one utterance = one encoder call, so the synchronous `InferVStreams` of the same API is used
instead of Lab 6's send/recv processes (which maximise FPS over a stream of images).

Status: the encoder wrapper is written; the CPU decoder is TO DO in phase P4, after P1 tells us
which HEF is available (Hailo's Whisper example, hailo-ai/hailo-apps "speech_recognition",
ships tiny/base encoders for Hailo-8L) and its exact input shape.
"""
from __future__ import annotations

import time

import numpy as np

from translator.stages.base import ASR, ASRResult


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
        print(f"Hailo encoder: input {self.input_info.name} {self.input_info.shape}, "
              f"output {self.output_info.name} {self.output_info.shape}")
        self._activation = self.network_group.activate(self.ng_params)
        self._activation.__enter__()   # keep the network active for the whole session

    def __call__(self, mel: np.ndarray) -> np.ndarray:
        """mel: log-mel features already reshaped to the HEF input shape (without batch dim)."""
        with self._InferVStreams(self.network_group, self.in_params, self.out_params) as pipe:
            out = pipe.infer({self.input_info.name: np.expand_dims(mel, 0).astype(np.float32)})
        return out[self.output_info.name]

    def close(self) -> None:
        self._activation.__exit__(None, None, None)
        self.target.release()


class HailoWhisperASR(ASR):
    def __init__(self, cfg: dict, num_threads: int = 4):
        try:
            import hailo_platform  # noqa: F401  (installed with `sudo apt install hailo-all`)
        except ImportError as e:
            raise RuntimeError("HailoRT not found: this backend only runs on the Pi 5 + Hailo-8L "
                               "(venv created with --system-site-packages, numpy<2)") from e
        self.encoder = HailoEncoder(cfg["encoder_hef"])
        self.chunk_s = cfg.get("chunk_s", 10)
        # TODO P4: log-mel front-end matching the HEF input (n_mels x frames for chunk_s seconds),
        #          CPU decoder with KV cache (ONNX Runtime or CTranslate2), greedy decoding.
        self.decoder = None

    def transcribe(self, audio: np.ndarray, lang: str | None = None) -> ASRResult:
        if self.decoder is None:
            raise NotImplementedError("Hailo Whisper: CPU decoder to be implemented in phase P4")
        t0 = time.perf_counter()
        enc = self.encoder(self._mel(audio))
        t1 = time.perf_counter()
        text, detected, avg_lp, n_tok = self.decoder(enc, lang)
        t2 = time.perf_counter()
        return ASRResult(text, detected, avg_lp, encoder_s=t1 - t0, decoder_s=t2 - t1, n_tokens=n_tok)

    def _mel(self, audio: np.ndarray) -> np.ndarray:
        raise NotImplementedError
