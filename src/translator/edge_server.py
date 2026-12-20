"""Edge server: FastAPI/WebSocket server running on the Raspberry Pi, the main server of the system
(same structure as Lab 7: lifespan, warm-up, one worker). The laptop's browser connects to it; in S3
it also reaches the cloud tier (Vast.ai) through its own SSH tunnel.

Run:  ./run.sh configs/s1_int8.yaml
  or  TRANSLATOR_CONFIG=configs/s1_int8.yaml uvicorn translator.edge_server:app --host 0.0.0.0 --port 8000
Protocol on /ws:
  browser -> server : binary frames, float32 PCM, 16 kHz mono
  server  -> browser: JSON text messages (caption / audio / done / busy / cloud); each "audio" message is
                      immediately followed by one binary message with the PCM16 chunk.
Load control (Lab 7): at most `queue_size` utterances wait; beyond that the utterance is dropped and
the browser receives {"type": "busy"} (the WebSocket equivalent of Lab 7's HTTP 429).
One client at a time (single-user translator).
"""
from __future__ import annotations

import asyncio
import json
import logging
import os
from contextlib import asynccontextmanager
from pathlib import Path

import numpy as np
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from translator.cloud_link import REMINDER
from translator.config import load_config
from translator.pipeline import AsyncPipeline, Pipeline
from translator.records import RecordWriter
from translator.stages.registry import build

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
log = logging.getLogger("server")

ROOT = Path(__file__).resolve().parents[2]
CLIENT = ROOT / "client"
cfg = load_config(os.environ.get("TRANSLATOR_CONFIG", ROOT / "configs" / "s1_int8.yaml"))


@asynccontextmanager
async def lifespan(app: FastAPI):
    writer = RecordWriter(ROOT / "results" / cfg["name"] / "live" / "records.jsonl")
    pipe = Pipeline(cfg, emit=lambda e, p: None, on_record=writer.write)
    log.info("config %s, model load time %s", cfg["name"], {k: round(v, 2) for k, v in pipe.load_s.items()})
    pipe.warmup()   # avoid the cold start on the first utterance
    log.info("warm-up done")
    app.state.pipe = pipe
    yield
    writer.close()
    if pipe.router is not None:
        log.info("cloud routing summary: %s", pipe.router.stats)
    pipe.close()
    if pipe.router is not None:
        log.warning(REMINDER)


app = FastAPI(title="EN<->KO live translator", lifespan=lifespan)
app.mount("/static", StaticFiles(directory=CLIENT), name="static")


@app.get("/")
def index() -> FileResponse:
    return FileResponse(CLIENT / "index.html")


@app.get("/health")
def health() -> dict:
    pipe = app.state.pipe
    return {"config": cfg["name"], "load_s": pipe.load_s, "cloud": pipe.cloud_status(),
            "routing": None if pipe.router is None else pipe.router.stats}


@app.websocket("/ws")
async def ws_endpoint(ws: WebSocket) -> None:
    await ws.accept()
    loop = asyncio.get_running_loop()
    out_q: asyncio.Queue = asyncio.Queue()
    pipe: Pipeline = app.state.pipe
    # emit() is called from worker threads -> hand messages to the event loop
    pipe.emit = lambda event, payload: loop.call_soon_threadsafe(out_q.put_nowait, (event, payload))
    vad = build("vad", cfg["vad"])
    queue_size = cfg["pipeline"].get("queue_size", 4)

    async def sender() -> None:
        while True:
            event, payload = await out_q.get()
            await ws.send_text(json.dumps(event, ensure_ascii=False))
            if payload is not None:
                await ws.send_bytes(payload)

    async def cloud_badge() -> None:
        """S3: tells the browser whether the cloud tier is reachable (badge), every 2 s."""
        while True:
            out_q.put_nowait(({"type": "cloud", **pipe.cloud_status()}, None))
            await asyncio.sleep(2)

    tasks = [asyncio.create_task(sender())]
    if pipe.cloud_status() is not None:
        tasks.append(asyncio.create_task(cloud_badge()))
    if cfg["pipeline"].get("mode") == "async":
        runner = AsyncPipeline(pipe, queue_size)
        runner.start()
        try_submit = runner.try_submit
    else:
        seq_q: asyncio.Queue = asyncio.Queue(queue_size)

        async def seq_worker() -> None:
            while True:
                utt = await seq_q.get()
                await asyncio.to_thread(pipe.process, utt)

        tasks.append(asyncio.create_task(seq_worker()))

        def try_submit(utt) -> bool:
            try:
                seq_q.put_nowait(utt)
                return True
            except asyncio.QueueFull:
                return False

    try:
        while True:
            msg = await ws.receive()
            if msg["type"] == "websocket.disconnect":
                raise WebSocketDisconnect(msg.get("code", 1000))
            if msg.get("text"):   # control message from the page: {"type": "lang", "value": "auto"|"en"|"ko"}
                ctl = json.loads(msg["text"])
                if ctl.get("type") == "lang" and ctl.get("value") in ("auto", "en", "ko"):
                    pipe.fixed_lang = None if ctl["value"] == "auto" else ctl["value"]
                    log.info("spoken language: %s", ctl["value"])
                continue
            data = msg.get("bytes")
            if not data:
                continue
            for utt in vad.feed(np.frombuffer(data, dtype=np.float32)):
                if not try_submit(utt):
                    log.warning("queue full, utterance %s dropped", utt.uid)
                    out_q.put_nowait(({"type": "busy", "uid": utt.uid}, None))
    except WebSocketDisconnect:
        pass
    finally:
        for t in tasks:
            t.cancel()
        if cfg["pipeline"].get("mode") == "async":
            await runner.stop()
