"""Reproducible benchmark: replay FLEURS utterances through VAD -> pipeline, exactly like the live server
(same queues, same workers), but from WAV files instead of the microphone.

    python bench/run_bench.py configs/s1_int8.yaml                                # latency, isolated sentences
    python bench/run_bench.py configs/s2_npu.yaml --back-to-back --gap 0.3        # continuous speech (throughput)

Two scenarios, as in Table 2 of the proposal:
  default         : ISOLATED sentences: the next sentence is fed only once the previous one is fully processed,
                    so caption_ms / audio_ms are the processing latency of one sentence (no queueing). Without
                    this, a condition slower than real time (RTF > 1, e.g. S0) would mostly measure the queue.
  --back-to-back  : sentences follow each other with only --gap seconds of silence, whatever the backlog:
                    sustained utterances / minute, queueing, overlap of the async pipeline (S2).

--pace realtime : audio is fed at 1x speed (32 ms frames), as a microphone would.
--pace fast     : no waiting between frames (stress test).
--gap           : seconds of silence appended after each utterance (>= min_silence_ms for the VAD to close it).
--oracle-vad    : skip the VAD, each file is one utterance (isolates the pipeline from VAD errors).
--no-warmup     : measure the cold start (first utterance with nothing pre-loaded), as in Lab 6.
--profile       : ONNX Runtime profiling of the TTS (per-operator breakdown, Lab 6 onnx_bench_profile.py).
--min-silence-ms: overrides vad.min_silence_ms (ablation: 300 / 500 / 800 ms).
--set KEY=VALUE : overrides any config field (repeatable), e.g. for the S1 one-change-at-a-time ablations:
                  --set asr.beam_size=5 --set mt.beam_size=5   (greedy vs beam)
                  --set asr.compute_type=float32 --set mt.compute_type=float32   (INT8 vs FP32 weights)
Perceived latency (with --pace realtime): measured from the real end of speech (last sample above an
energy threshold in the WAV file), i.e. it also includes the VAD's silence wait (min_silence_ms).
Output: results/<config>/<run>/records.jsonl + run.json (peak RAM, CPU load, SoC temperature,
        model load time, settings)
        [+ ort_ops.json and the raw ORT traces with --profile].
"""
from __future__ import annotations

import argparse
import asyncio
import logging
import collections
import json
import shutil
import sys
import threading
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import psutil
import soundfile as sf

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from translator.cloud_link import REMINDER  # noqa: E402
from translator.config import load_config  # noqa: E402
from translator.pipeline import AsyncPipeline, Pipeline  # noqa: E402
from translator.records import RecordWriter, Utterance  # noqa: E402
from translator.stages.registry import build  # noqa: E402

FRAME = 512
SR = 16_000


def speech_end_sample(audio: np.ndarray, frame: int = 320, rel_thr: float = 0.05) -> int:
    """Index of the end of the last 20 ms frame whose RMS energy is above rel_thr * max RMS
    (FLEURS files contain some trailing silence after the last word)."""
    n = len(audio) // frame
    if n == 0:
        return len(audio)
    rms = np.sqrt((audio[: n * frame].reshape(n, frame) ** 2).mean(axis=1))
    voiced = np.nonzero(rms > rel_thr * rms.max())[0]
    return int((voiced[-1] + 1) * frame) if len(voiced) else len(audio)


def soc_temp_c() -> float | None:
    """SoC temperature on the Raspberry Pi (same value as `vcgencmd measure_temp`); None elsewhere."""
    try:
        return int(Path("/sys/class/thermal/thermal_zone0/temp").read_text()) / 1000
    except (OSError, ValueError):
        return None


class ResourceMonitor:
    """Background sampling: peak resident memory of this process (MB), system CPU load (%) and
    SoC temperature (degrees C). CPU and temperature show S2's expected lower CPU / thermal load."""

    def __init__(self, interval=0.05, slow_every=10):
        self.peak, self._stop = 0.0, threading.Event()
        self._p = psutil.Process()
        self.cpu: list[float] = []
        self.temp: list[float] = []
        self.measuring = False   # CPU / temperature are only kept during the measured part (after warm-up)
        psutil.cpu_percent(None)
        threading.Thread(target=self._run, args=(interval, slow_every), daemon=True).start()

    def _run(self, interval, slow_every):
        k = 0
        while not self._stop.is_set():
            self.peak = max(self.peak, self._p.memory_info().rss / 2**20)
            k += 1
            if k % slow_every == 0:          # every 0.5 s
                cpu, temp = psutil.cpu_percent(None), soc_temp_c()
                if self.measuring:
                    self.cpu.append(cpu)
                    if temp is not None:
                        self.temp.append(temp)
            time.sleep(interval)

    def stop(self) -> dict:
        self._stop.set()
        return {"peak_rss_mb": self.peak,
                "cpu_mean_pct": float(np.mean(self.cpu)) if self.cpu else None,
                "temp_start_c": self.temp[0] if self.temp else None,
                "temp_max_c": max(self.temp) if self.temp else None}


def apply_overrides(cfg: dict, items: list[str]) -> None:
    """--set asr.beam_size=5 -> cfg["asr"]["beam_size"] = 5 (value parsed as YAML: numbers, booleans)."""
    import yaml

    for item in items:
        key, _, value = item.partition("=")
        if not value:
            raise SystemExit(f"--set {item}: expected KEY=VALUE")
        *path, last = key.split(".")
        d = cfg
        for k in path:
            d = d.setdefault(k, {})
        d[last] = yaml.safe_load(value)


def ort_op_breakdown(trace_files: list[str], top: int = 15) -> list[dict]:
    """Per-operator time summed over all runs (same parsing as Lab 6 onnx_bench_profile.py)."""
    ops, counts = collections.defaultdict(float), collections.defaultdict(int)
    for f in trace_files:
        for e in json.load(open(f)):
            args, name = e.get("args", {}), e.get("name", "")
            if e.get("cat") == "Node" and "op_name" in args \
                    and not name.endswith(("_fence_before", "_fence_after")):
                ops[args["op_name"]] += e["dur"]          # microseconds
                counts[args["op_name"]] += 1
    total = sum(ops.values()) or 1.0
    rows = [{"op": k, "total_ms": v / 1e3, "pct": 100 * v / total, "calls": counts[k]}
            for k, v in sorted(ops.items(), key=lambda t: -t[1])[:top]]
    print(f"\n{'op':28s}{'total (ms)':>12s}{'%':>8s}{'calls':>8s}")
    for r in rows:
        print(f"{r['op']:28s}{r['total_ms']:12.2f}{r['pct']:8.1f}{r['calls']:8d}")
    return rows


async def run(pipe: Pipeline, cfg: dict, items: list[dict], args, mon: ResourceMonitor) -> float:
    """Returns the wall time of the measured part (warm-up excluded) for utterances / minute."""
    if not args.no_warmup:
        print("warm-up ...")
        pipe.warmup()
    t_start = time.perf_counter()
    mon.measuring = True

    if cfg["pipeline"].get("mode") == "async":
        runner = AsyncPipeline(pipe, cfg["pipeline"].get("queue_size", 4))
        runner.start()
        submit, join = runner.submit, runner.join
    else:
        q: asyncio.Queue = asyncio.Queue()

        async def worker():
            while True:
                utt = await q.get()
                await asyncio.to_thread(pipe.process, utt)
                q.task_done()

        task = asyncio.create_task(worker())
        submit, join = q.put, q.join

    vad = None if args.oracle_vad else build("vad", cfg["vad"])
    gap = np.zeros(int(args.gap * SR), dtype=np.float32)
    for k, it in enumerate(items):
        audio, sr = sf.read(ROOT / "data" / "fleurs" / it["path"], dtype="float32")
        assert sr == SR, f"{it['path']}: expected 16 kHz, got {sr}"
        meta = {"fleurs_uid": it["uid"], "lang": it["lang"], "transcription": it["transcription"],
                "ref_translation": it["ref_translation"], "ref_tgt_lang": it["tgt_lang"]}
        end = speech_end_sample(audio)
        if vad is None:
            if args.pace == "realtime":
                await asyncio.sleep(len(audio) / SR)
            t = time.perf_counter()
            await submit(Utterance(it["uid"], audio, t, {**meta, "t_speech_end": t - (len(audio) - end) / SR}))
            if not args.back_to_back:
                await join()
            continue
        stream = np.concatenate([audio, gap])
        n_seg, t_speech_end = 0, None
        for i in range(0, len(stream), FRAME):
            t0 = time.perf_counter()
            if t_speech_end is None and i + FRAME > end:      # this frame contains the last speech sample
                t_speech_end = t0 + (end - i) / SR
            for utt in vad.feed(stream[i:i + FRAME]):
                utt.uid, utt.meta = f"{it['uid']}#{n_seg}", {**meta, "t_speech_end": t_speech_end}
                n_seg += 1
                await submit(utt)
            if args.pace == "realtime":
                await asyncio.sleep(max(0.0, FRAME / SR - (time.perf_counter() - t0)))
        if k == len(items) - 1 or not args.back_to_back:
            # end of the stream (or of an isolated sentence): close the last utterance even if the gap was
            # shorter than min_silence_ms
            for utt in vad.flush():
                utt.uid, utt.meta = f"{it['uid']}#{n_seg}", {**meta, "t_speech_end": t_speech_end}
                n_seg += 1
                await submit(utt)
        if n_seg == 0:
            print(f"warning: VAD produced no utterance for {it['uid']} (merged with the next sentence "
                  f"if --gap < min_silence_ms)")
        print(f"[{k + 1}/{len(items)}] fed {it['uid']} ({len(audio) / SR:.1f}s, {n_seg} segment(s))")
        if not args.back_to_back:
            await join()                                      # isolated sentences: wait until processed
    await join()
    wall = time.perf_counter() - t_start
    mon.measuring = False
    if cfg["pipeline"].get("mode") == "async":
        await runner.stop()
    else:
        task.cancel()
    return wall


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("config")
    ap.add_argument("--manifest", default=str(ROOT / "data" / "fleurs" / "manifest.jsonl"))
    ap.add_argument("--lang", choices=["en", "ko", "both"], default="both")
    ap.add_argument("--limit", type=int, default=0,
                    help="keep the first N utterances of EACH language (quick test runs)")
    ap.add_argument("--pace", choices=["realtime", "fast"], default="realtime")
    ap.add_argument("--gap", type=float, default=1.0, help="seconds of silence after each sentence")
    ap.add_argument("--back-to-back", action="store_true",
                    help="feed sentences continuously (throughput); default: isolated sentences (latency)")
    ap.add_argument("--oracle-vad", action="store_true")
    ap.add_argument("--no-warmup", action="store_true", help="measure the cold start")
    ap.add_argument("--profile", action="store_true", help="ONNX Runtime profiling of the TTS")
    ap.add_argument("--min-silence-ms", type=int, help="override vad.min_silence_ms (ablation)")
    ap.add_argument("--set", action="append", default=[], metavar="KEY=VALUE",
                    help="override a config field, e.g. asr.beam_size=5 (repeatable, for ablations)")
    ap.add_argument("--tag", default="", help="suffix of the run folder, e.g. 'beam5' for an ablation")
    args = ap.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    cfg = load_config(args.config)
    if args.min_silence_ms is not None:
        cfg["vad"]["min_silence_ms"] = args.min_silence_ms
        args.tag = args.tag or f"sil{args.min_silence_ms}"
    if args.set:
        apply_overrides(cfg, args.set)
        args.tag = args.tag or "_".join(s.replace("=", "-") for s in args.set)
    items = [json.loads(l) for l in open(args.manifest, encoding="utf-8")]
    items = [it for it in items if args.lang == "both" or it["lang"] == args.lang]
    if args.limit:
        kept = {lang: [it for it in items if it["lang"] == lang][: args.limit] for lang in ("en", "ko")}
        # alternate EN / KO, like a conversation
        items = [it for pair in zip(kept["en"], kept["ko"]) for it in pair] or kept["en"] or kept["ko"]

    run_name = datetime.now().strftime("%Y%m%d-%H%M%S") + (f"-{args.tag}" if args.tag else "")
    out = ROOT / "results" / cfg["name"] / run_name
    writer = RecordWriter(out / "records.jsonl")
    mon = ResourceMonitor()
    pipe = Pipeline(cfg, emit=lambda e, p: None, on_record=writer.write, profile=args.profile)
    print("model load time (s):", {k: round(v, 2) for k, v in pipe.load_s.items()})
    wall = asyncio.run(run(pipe, cfg, items, args, mon))
    writer.close()
    info = {"config": cfg, "args": vars(args), "n_items": len(items), "wall_s": wall,
            **mon.stop(), "load_s": pipe.load_s}
    if args.profile:
        traces = [shutil.move(f, out / Path(f).name) for f in pipe.tts.end_profiling()]
        rows = ort_op_breakdown([str(t) for t in traces])
        (out / "ort_ops.json").write_text(json.dumps(rows, indent=2), encoding="utf-8")
    if pipe.router is not None:
        info["routing"] = pipe.router.stats
        print("cloud routing:", pipe.router.stats)
    pipe.close()
    (out / "run.json").write_text(json.dumps(info, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"done in {wall:.1f}s, peak RSS {info['peak_rss_mb']:.0f} MB -> {out}")
    if pipe.router is not None:
        print("\033[33m" + REMINDER + "\033[0m")


if __name__ == "__main__":
    main()
