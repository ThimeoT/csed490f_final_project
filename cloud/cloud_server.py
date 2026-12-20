"""Cloud tier (S3), runs on the Vast.ai RTX 4090: Whisper-large-v3-turbo + NLLB-3.3B (OpenNMT CTranslate2 INT8 weights), FP16 compute on GPU.

Installed and started by `python scripts/cloud.py up` (copies this folder, runs setup.sh then start.sh).
It listens on 127.0.0.1:8001 only: the Raspberry Pi reaches it through its SSH tunnel.

Endpoints
  GET  /ping     -> {"ok": true}                      (RTT probe of the edge router)
  GET  /health   -> GPU, memory, models, uptime, requests, idle time
  POST /asr_mt   body = int16 PCM 16 kHz mono         -> {text, lang, avg_logprob, translation, tgt_lang, server_s}
  POST /asr, /mt                                       (single stages, for tests)

Idle auto-stop (safety net against forgotten instances): after IDLE_STOP_MIN minutes without any
request (default 30, 0 = disabled), the instance stops itself with the instance-level API key that
Vast.ai puts in the container (CONTAINER_ID, CONTAINER_API_KEY). Stopping ends GPU billing; storage is
still billed until `python scripts/cloud.py down` destroys the instance.
"""
from __future__ import annotations

import asyncio
import logging
import os
import subprocess
import threading
import time
from contextlib import asynccontextmanager

import numpy as np
from fastapi import FastAPI, Request
from pydantic import BaseModel

ASR_MODEL = os.environ.get("ASR_MODEL", "large-v3-turbo")
MT_MODEL = os.environ.get("MT_MODEL", "models/nllb-3.3B-ct2")
MT_TOKENIZER = os.environ.get("MT_TOKENIZER", "facebook/nllb-200-3.3B")
COMPUTE = os.environ.get("COMPUTE_TYPE", "float16")   # Whisper: float16 | int8_float16
# NLLB-3.3B: its weights are already INT8 (OpenNMT conversion). Computed in plain float16 on the RTX 4090 it
# sometimes degenerates into special tokens only (empty translation, seen on 2026-12-21); int8_float16 is stable.
MT_COMPUTE = os.environ.get("MT_COMPUTE_TYPE", "int8_float16")
IDLE_STOP_MIN = float(os.environ.get("IDLE_STOP_MIN", "30"))
NLLB = {"en": "eng_Latn", "ko": "kor_Hang"}

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
log = logging.getLogger("cloud_server")
M: dict = {}
STATE = {"started": time.time(), "last_request": time.time(), "requests": 0, "ready": False}


def gpu_info() -> dict:
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=name,memory.used,memory.total,utilization.gpu",
                              "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=5).stdout
        name, used, total, util = [x.strip() for x in out.strip().splitlines()[0].split(",")]
        return {"name": name, "memory_used_mb": int(used), "memory_total_mb": int(total), "util_pct": int(util)}
    except Exception as e:
        return {"error": str(e)}


def idle_watchdog() -> None:
    if IDLE_STOP_MIN <= 0:
        log.info("idle auto-stop disabled")
        return
    cid, key = os.environ.get("CONTAINER_ID"), os.environ.get("CONTAINER_API_KEY")
    log.info("idle auto-stop: the instance stops itself after %.0f min without requests", IDLE_STOP_MIN)
    while True:
        time.sleep(60)
        idle_min = (time.time() - STATE["last_request"]) / 60
        if idle_min >= IDLE_STOP_MIN:
            if not (cid and key):
                log.warning("idle for %.0f min but CONTAINER_ID / CONTAINER_API_KEY are not set: "
                            "cannot stop the instance automatically, destroy it with `scripts/cloud.py down`",
                            idle_min)
                return
            log.warning("idle for %.0f min -> stopping instance %s", idle_min, cid)
            subprocess.run(["vastai", "stop", "instance", cid, "--api-key", key])
            return


@asynccontextmanager
async def lifespan(app: FastAPI):
    import ctranslate2
    from faster_whisper import WhisperModel
    from transformers import AutoTokenizer

    log.info("loading %s (faster-whisper, %s) ...", ASR_MODEL, COMPUTE)
    M["asr"] = WhisperModel(ASR_MODEL, device="cuda", compute_type=COMPUTE)
    log.info("loading %s (CTranslate2, %s) ...", MT_MODEL, MT_COMPUTE)
    M["mt"] = ctranslate2.Translator(MT_MODEL, device="cuda", compute_type=MT_COMPUTE)
    M["tok"] = AutoTokenizer.from_pretrained(MT_TOKENIZER)
    _asr(np.zeros(16_000, dtype=np.float32), "en")  # warm-up
    if not _mt("Thank you very much.", "en", "ko"):   # fail loudly instead of serving empty translations
        raise RuntimeError(f"MT warm-up returned an empty translation ({MT_MODEL}, {MT_COMPUTE})")
    STATE["ready"], STATE["last_request"] = True, time.time()
    log.info("cloud tier ready: %s", gpu_info())
    threading.Thread(target=idle_watchdog, daemon=True).start()
    yield


app = FastAPI(title="cloud tier", lifespan=lifespan)


@app.middleware("http")
async def count_requests(request: Request, call_next):
    if request.url.path not in ("/ping", "/health"):   # probes do not reset the idle timer
        STATE["requests"] += 1
        STATE["last_request"] = time.time()
    return await call_next(request)


def _audio(body: bytes) -> np.ndarray:
    return np.frombuffer(body, dtype=np.int16).astype(np.float32) / 32768


def _asr(audio: np.ndarray, lang: str | None) -> dict:
    segs, info = M["asr"].transcribe(audio, language=lang, beam_size=1, vad_filter=False,
                                     without_timestamps=True, condition_on_previous_text=False)
    segs = list(segs)
    lang = lang or (info.language if info.language in NLLB else "en")
    return {"text": " ".join(s.text.strip() for s in segs).strip(), "lang": lang,
            "avg_logprob": float(np.mean([s.avg_logprob for s in segs])) if segs else None}


def _mt(text: str, src: str, tgt: str) -> str:
    if not text:
        return ""
    tok = M["tok"]
    tok.src_lang = NLLB[src]
    toks = tok.convert_ids_to_tokens(tok.encode(text))
    # same decoding limits as the edge tier (src/translator/stages/base.py: NO_REPEAT_NGRAM, mt_max_tokens)
    hyp = M["mt"].translate_batch([toks], target_prefix=[[NLLB[tgt]]], beam_size=1,
                                  max_decoding_length=min(256, 2 * len(toks) + 10) + 1,
                                  no_repeat_ngram_size=4)[0].hypotheses[0][1:]
    return tok.decode(tok.convert_tokens_to_ids(hyp), skip_special_tokens=True).strip()


@app.get("/ping")
def ping() -> dict:
    return {"ok": True}


@app.get("/health")
def health() -> dict:
    now = time.time()
    return {"ready": STATE["ready"], "gpu": gpu_info(), "asr_model": ASR_MODEL, "mt_model": MT_MODEL,
            "compute_type": COMPUTE, "mt_compute_type": MT_COMPUTE, "uptime_min": round((now - STATE["started"]) / 60, 1),
            "requests": STATE["requests"], "idle_min": round((now - STATE["last_request"]) / 60, 1),
            "idle_stop_min": IDLE_STOP_MIN}


# Model calls run in a worker thread (asyncio.to_thread): blocking the event loop would also block /ping,
# so the edge router would measure the inference time as network RTT and believe the cloud tier is down.
@app.post("/asr")
async def asr(request: Request, lang: str | None = None) -> dict:
    return await asyncio.to_thread(_asr, _audio(await request.body()), lang)


class MTReq(BaseModel):
    text: str
    src: str
    tgt: str


@app.post("/mt")
def mt(req: MTReq) -> dict:
    return {"translation": _mt(req.text, req.src, req.tgt)}


@app.post("/asr_mt")
async def asr_mt(request: Request, lang: str | None = None) -> dict:
    audio = _audio(await request.body())
    return await asyncio.to_thread(_asr_mt, audio, lang)


def _asr_mt(audio: np.ndarray, lang: str | None) -> dict:
    """server_s = GPU compute only; the edge subtracts it from its round trip to get the network time."""
    t0 = time.perf_counter()
    r = _asr(audio, lang)
    tgt = "ko" if r["lang"] == "en" else "en"
    r.update(translation=_mt(r["text"], r["lang"], tgt), tgt_lang=tgt, server_s=time.perf_counter() - t0)
    return r
