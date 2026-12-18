"""S3 adaptive router: decides, per utterance, whether to use the edge tier (Pi) or the cloud tier
(RTX 4090). Two decision points:
  - pre-ASR : duration and edge queue depth  -> send the audio to the cloud tier;
  - post-ASR: low edge ASR confidence        -> redo ASR + MT on the cloud tier.
Offloading is only allowed when the measured network RTT is below `max_rtt_ms`.
Each decision returns the reason (logged and stored in the records) or None (stay on the edge).
"""
from __future__ import annotations

import logging
import threading
import time
from typing import Callable

log = logging.getLogger("router")


class Router:
    def __init__(self, cfg: dict, rtt_probe: Callable[[], float | None] | None = None):
        self.cfg = cfg
        self.rtt_ms: float | None = None
        self._probe = rtt_probe
        self._was_available: bool | None = None
        self.stats = {"edge": 0, "long_utterance": 0, "edge_backlog": 0, "low_asr_confidence": 0}
        if rtt_probe is not None:
            threading.Thread(target=self._probe_loop, daemon=True).start()

    def _probe_loop(self) -> None:
        while True:
            self.rtt_ms = self._probe()
            available = self.cloud_available()
            if available != self._was_available:   # log state changes only
                if available:
                    log.info("cloud tier: reachable (RTT %.0f ms) -> offloading enabled", self.rtt_ms)
                elif self.rtt_ms is None:
                    log.warning("cloud tier: unreachable -> everything runs on the edge")
                else:
                    log.warning("cloud tier: RTT %.0f ms > %s ms -> everything runs on the edge",
                                self.rtt_ms, self.cfg.get("max_rtt_ms", 300))
                self._was_available = available
            time.sleep(self.cfg.get("rtt_probe_interval_s", 2))

    def cloud_available(self) -> bool:
        return self.rtt_ms is not None and self.rtt_ms <= self.cfg.get("max_rtt_ms", 300)

    def status(self) -> dict:
        return {"state": "connected" if self.cloud_available() else "unavailable",
                "rtt_ms": None if self.rtt_ms is None else round(self.rtt_ms)}

    def pre_asr(self, duration_s: float, queue_depth: int) -> str | None:
        if not self.cloud_available():
            return None
        if duration_s > self.cfg.get("max_local_duration_s", 6.0):
            return "long_utterance"
        if queue_depth > self.cfg.get("max_queue_depth", 2):
            return "edge_backlog"
        return None

    def post_asr(self, avg_logprob: float | None) -> str | None:
        if not self.cloud_available() or avg_logprob is None:
            return None
        return "low_asr_confidence" if avg_logprob < self.cfg.get("min_avg_logprob", -0.8) else None
