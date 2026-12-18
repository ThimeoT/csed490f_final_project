"""Client of the cloud tier (cloud/cloud_server.py on the Vast.ai RTX 4090), reached through the SSH
tunnel opened by translator.cloud_link. Only the Raspberry Pi (edge tier) talks to the cloud tier."""
from __future__ import annotations

import time

import numpy as np

from translator.stages.base import ASR, MT, ASRResult


class CloudClient:
    def __init__(self, url: str, timeout_s: float = 10.0):
        import httpx

        self.url = url
        self.http = httpx.Client(base_url=url, timeout=timeout_s)

    def rtt_ms(self) -> float | None:
        """Round-trip time of an empty request; None if the cloud tier is unreachable."""
        try:
            t0 = time.perf_counter()
            self.http.get("/ping", timeout=2.0).raise_for_status()
            return (time.perf_counter() - t0) * 1000
        except Exception:
            return None

    def health(self) -> dict | None:
        try:
            return self.http.get("/health", timeout=5.0).json()
        except Exception:
            return None

    def asr_mt(self, audio: np.ndarray, lang: str | None) -> dict:
        """Cloud ASR + MT in a single round trip. Audio is sent as int16 (half the bytes of float32)."""
        pcm16 = (np.clip(audio, -1, 1) * 32767).astype(np.int16).tobytes()
        params = {"lang": lang} if lang else {}
        r = self.http.post("/asr_mt", params=params, content=pcm16,
                           headers={"Content-Type": "application/octet-stream"})
        r.raise_for_status()
        return r.json()   # {text, lang, avg_logprob, translation, tgt_lang, server_s}

    def close(self) -> None:
        self.http.close()


class CloudASR(ASR):
    """Cloud-only ASR backend (backend: cloud), e.g. to measure the cloud tier alone."""

    def __init__(self, cfg: dict, num_threads: int = 4):
        self.client = CloudClient(cfg["url"], cfg.get("timeout_s", 10))

    def transcribe(self, audio: np.ndarray, lang: str | None = None) -> ASRResult:
        pcm16 = (np.clip(audio, -1, 1) * 32767).astype(np.int16).tobytes()
        r = self.client.http.post("/asr", params={"lang": lang} if lang else {}, content=pcm16)
        r.raise_for_status()
        d = r.json()
        return ASRResult(d["text"], d["lang"], d.get("avg_logprob"))


class CloudMT(MT):
    def __init__(self, cfg: dict, num_threads: int = 4):
        self.client = CloudClient(cfg["url"], cfg.get("timeout_s", 10))

    def translate(self, text: str, src: str, tgt: str) -> str:
        r = self.client.http.post("/mt", json={"text": text, "src": src, "tgt": tgt})
        r.raise_for_status()
        return r.json()["translation"]
