"""ASR -> MT -> TTS pipeline built from a config.

- `Pipeline.process()`        : sequential execution (S0/S1), one utterance at a time.
- `AsyncPipeline`             : producer-consumer queues (S2/S3), one worker per stage, so that
                                utterance n+1 can be transcribed while utterance n is synthesised.
Results are pushed through `emit(event: dict, payload: bytes | None)`:
  {"type": "caption", ...}  then  {"type": "audio", ...} + PCM16 bytes (one per TTS chunk)
  then {"type": "done", ...}.
"""
from __future__ import annotations

import asyncio
import logging
import time
from typing import Callable

from translator.records import Utterance, UtteranceRecord
from translator.router import Router
from translator.stages.base import other_lang
from translator.stages.registry import build
from translator.cloud_link import CloudLink
from translator.stages.cloud import CloudClient

log = logging.getLogger("pipeline")
Emit = Callable[[dict, "bytes | None"], None]
now = time.perf_counter


def timings(rec: UtteranceRecord) -> dict[str, int]:
    """Per-utterance latencies in ms for the live display (browser + server log); the benchmark computes the
    same quantities from the records (bench/analyze.py). Only the values already known are included."""
    ms = lambda a, b: round((b - a) * 1000) if a and b else None  # noqa: E731
    t = {"caption_ms": ms(rec.t_vad_end, rec.t_mt_end), "audio_ms": ms(rec.t_vad_end, rec.t_first_audio),
         "queue_ms": ms(rec.t_vad_end, rec.t_asr_start)}
    if rec.route == "cloud":
        t["cloud_ms"] = ms(rec.t_asr_start, rec.t_mt_end)
    else:
        t["asr_ms"] = ms(rec.t_asr_start, rec.t_asr_end)
        if rec.asr_encoder_s is not None:
            t["enc_ms"], t["dec_ms"] = round(rec.asr_encoder_s * 1000), round(rec.asr_decoder_s * 1000)
        t["mt_ms"] = ms(rec.t_asr_end, rec.t_mt_end)
    t["tts_ms"] = ms(rec.t_tts_start, rec.t_tts_end)
    return {k: v for k, v in t.items() if v is not None}


class Pipeline:
    def __init__(self, cfg: dict, emit: Emit, on_record: Callable[[UtteranceRecord], None] | None = None,
                 profile: bool = False):
        self.cfg = cfg
        self.emit = emit
        self.on_record = on_record or (lambda r: None)
        threads = cfg["pipeline"].get("num_threads", 4)
        self.load_s: dict[str, float] = {}   # model load time per stage (Lab 8 measures it too)
        t0 = now()
        self.asr = build("asr", cfg["asr"], num_threads=threads)
        self.load_s["asr"] = now() - t0
        t0 = now()
        self.mt = build("mt", cfg["mt"], num_threads=threads)
        self.load_s["mt"] = now() - t0
        t0 = now()
        self.tts = build("tts", cfg["tts"], num_threads=threads, profile=profile)
        self.load_s["tts"] = now() - t0
        self.load_s["total"] = sum(self.load_s.values())
        self.fixed_lang = None if cfg.get("source_lang", "auto") == "auto" else cfg["source_lang"]
        self.router = self.cloud = self.link = None
        rcfg, ccfg = cfg.get("router") or {}, cfg.get("cloud") or {}
        if rcfg.get("enabled"):
            # S3: open the edge -> cloud SSH tunnel, then probe the cloud tier every few seconds
            self.link = CloudLink(ccfg)
            self.cloud = CloudClient(self.link.start(), ccfg.get("timeout_s", 10))

            def probe() -> float | None:
                self.link.ensure_alive()
                return self.cloud.rtt_ms()

            self.router = Router(rcfg, rtt_probe=probe)

    def cloud_status(self) -> dict | None:
        """{"state": "connected"|"unavailable", "rtt_ms": ...} for the browser badge, None without S3."""
        return None if self.router is None else self.router.status()

    def close(self) -> None:
        if self.link is not None:
            self.link.stop()

    def warmup(self) -> None:
        self.asr.warmup()
        self.mt.warmup()
        self.tts.warmup()

    # ---- steps (shared by the sequential and the async pipeline) ----
    def step_asr_mt(self, utt: Utterance, queue_depth: int = 0) -> UtteranceRecord:
        rec = UtteranceRecord(uid=utt.uid, config=self.cfg["name"], duration_s=utt.duration_s,
                              t_vad_end=utt.t_vad_end, queue_depth=queue_depth, meta=utt.meta,
                              vad_s=utt.vad_s, vad_frames=utt.vad_frames)
        rec.t_asr_start = now()
        if self.router is not None:
            rec.net_rtt_ms = self.router.rtt_ms
            reason = self.router.pre_asr(utt.duration_s, queue_depth)
            if reason and self._offload(utt, rec, reason):
                return self._caption(rec)

        r = self.asr.transcribe(utt.audio, self.fixed_lang)
        rec.t_asr_end = now()
        rec.asr_text, rec.src_lang, rec.asr_avg_logprob = r.text, r.lang, r.avg_logprob
        rec.asr_encoder_s, rec.asr_decoder_s, rec.asr_tokens = r.encoder_s, r.decoder_s, r.n_tokens
        rec.tgt_lang = other_lang(r.lang)

        if self.router is not None:
            reason = self.router.post_asr(r.avg_logprob)
            if reason:
                edge_asr_s = rec.t_asr_end - rec.t_asr_start
                if self._offload(utt, rec, reason):
                    rec.edge_asr_s = edge_asr_s   # edge work thrown away, kept for the analysis
                    return self._caption(rec)
            self.router.stats["edge"] += 1

        rec.mt_text = self.mt.translate(rec.asr_text, rec.src_lang, rec.tgt_lang)
        rec.t_mt_end = now()
        rec.mt_tokens = self.mt.last_n_tokens
        return self._caption(rec)

    def _offload(self, utt: Utterance, rec: UtteranceRecord, reason: str) -> bool:
        t0 = now()
        try:
            d = self.cloud.asr_mt(utt.audio, self.fixed_lang)
        except Exception as e:
            log.warning("utterance %s: cloud request failed (%s) -> processed on the edge", utt.uid, e)
            return False   # network failure -> fall back to the edge tier
        rec.cloud_roundtrip_s, rec.cloud_server_s = now() - t0, d.get("server_s")
        log.info("utterance %s (%.1f s) -> cloud [%s], %.0f ms round trip",
                 utt.uid, utt.duration_s, reason, rec.cloud_roundtrip_s * 1000)
        self.router.stats[reason] += 1
        rec.route, rec.route_reason = "cloud", reason
        # the cloud tier does ASR + MT in one request: no edge ASR / MT split for this utterance
        rec.asr_encoder_s = rec.asr_decoder_s = rec.asr_tokens = rec.mt_tokens = None
        rec.asr_text, rec.src_lang, rec.asr_avg_logprob = d["text"], d["lang"], d.get("avg_logprob")
        rec.mt_text, rec.tgt_lang = d["translation"], d["tgt_lang"]
        rec.t_asr_end = rec.t_mt_end = now()
        return True

    def _caption(self, rec: UtteranceRecord) -> UtteranceRecord:
        self.emit({"type": "caption", "uid": rec.uid, "src_lang": rec.src_lang, "tgt_lang": rec.tgt_lang,
                   "src_text": rec.asr_text, "tgt_text": rec.mt_text, "route": rec.route, "reason": rec.route_reason,
                   "config": self.cfg["name"], "timing": timings(rec)}, None)
        return rec

    def step_tts(self, rec: UtteranceRecord) -> UtteranceRecord:
        rec.t_tts_start = now()
        for chunk in self.tts.synthesize(rec.mt_text, rec.tgt_lang):
            if not rec.t_first_audio:
                rec.t_first_audio = now()
            self.emit({"type": "audio", "uid": rec.uid, "sample_rate": chunk.sample_rate}, chunk.pcm16)
        rec.t_tts_end = now()
        t = timings(rec)
        self.emit({"type": "done", "uid": rec.uid, "timing": t}, None)
        log.info("%s [%s->%s, %s, %.1f s of speech] caption %s ms | audio %s ms | %s\n    %s\n    %s",
                 rec.uid, rec.src_lang, rec.tgt_lang, rec.route if not rec.route_reason
                 else f"cloud: {rec.route_reason}", rec.duration_s, t.get("caption_ms"), t.get("audio_ms"),
                 "  ".join(f"{k[:-3]} {v}" for k, v in t.items() if k not in ("caption_ms", "audio_ms")),
                 rec.asr_text, rec.mt_text)
        self.on_record(rec)
        return rec

    def process(self, utt: Utterance) -> UtteranceRecord:
        return self.step_tts(self.step_asr_mt(utt))


class AsyncPipeline:
    """Producer-consumer version: VAD -> [q_in] -> ASR(+MT) worker -> [q_tts] -> TTS worker.
    Blocking model calls run in threads (asyncio.to_thread); ONNX Runtime / CTranslate2 release the GIL."""

    def __init__(self, pipe: Pipeline, queue_size: int = 4):
        self.pipe = pipe
        self.q_in: asyncio.Queue = asyncio.Queue(queue_size)
        self.q_tts: asyncio.Queue = asyncio.Queue(queue_size)
        self._tasks: list[asyncio.Task] = []

    def start(self) -> None:
        self._tasks = [asyncio.create_task(self._asr_worker()), asyncio.create_task(self._tts_worker())]

    async def submit(self, utt: Utterance) -> None:
        """Waits for a free slot (benchmark: no utterance is dropped)."""
        await self.q_in.put(utt)

    def try_submit(self, utt: Utterance) -> bool:
        """Live server: refuses the utterance when the queue is full (Lab 7's bounded queue -> 429)."""
        try:
            self.q_in.put_nowait(utt)
            return True
        except asyncio.QueueFull:
            return False

    async def join(self) -> None:
        await self.q_in.join()
        await self.q_tts.join()

    async def _asr_worker(self) -> None:
        while True:
            utt = await self.q_in.get()
            rec = await asyncio.to_thread(self.pipe.step_asr_mt, utt, self.q_in.qsize())
            await self.q_tts.put(rec)
            self.q_in.task_done()

    async def _tts_worker(self) -> None:
        while True:
            rec = await self.q_tts.get()
            await asyncio.to_thread(self.pipe.step_tts, rec)
            self.q_tts.task_done()

    async def stop(self) -> None:
        for t in self._tasks:
            t.cancel()
