"""Aggregate benchmark runs into the comparison table (Table 2 of the proposal + quality).

    python bench/analyze.py results/s0_baseline/<run> results/s1_int8/<run> ... [--plot results/comparison.png]

Latencies in ms, summarised as mean / p50 / p95 / max (Lab 7 style), measured from the end of speech:
  caption_ms = t_mt_end - t_vad_end         first translated caption
  audio_ms   = t_first_audio - t_vad_end    first playable audio chunk
  queue_ms   = t_asr_start - t_vad_end      time waiting before ASR starts
Per stage: VAD (compute per utterance and per 32 ms frame), ASR (encoder / decoder), MT, TTS (from the
moment the TTS worker starts, so the async TTS queue wait is not counted), network transfer of offloaded
utterances (round trip - cloud compute = RTT + serialization); decoder tokens/s (ASR and MT);
cold start (first utterance) vs steady state (Lab 6); model load time; offload ratio for S3.
Throughput: RTF = processing time (VAD + ASR + MT + TTS compute) / audio duration; utterances per minute
over the measured part of the run (warm-up excluded). Resources: peak RSS, mean CPU load, SoC temperature.
Quality: WER (EN) / CER (KO) of the ASR, BLEU + chrF of the translation (sacrebleu).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import sys

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from translator.textnorm import normalize  # noqa: E402


def load_run(run: Path) -> tuple[pd.DataFrame, dict]:
    df = pd.read_json(run / "records.jsonl", lines=True)
    info = json.loads((run / "run.json").read_text(encoding="utf-8"))
    return df, info


def quality(df: pd.DataFrame) -> dict:
    import jiwer
    import sacrebleu

    # merge the VAD segments of the same FLEURS sentence back together
    m = pd.json_normalize(df["meta"])
    d = pd.concat([df[["asr_text", "mt_text"]], m], axis=1).groupby("fleurs_uid").agg(
        lang=("lang", "first"), asr=("asr_text", " ".join), mt=("mt_text", " ".join),
        ref_asr=("transcription", "first"), ref_mt=("ref_translation", "first"))
    out = {}
    for lang, g in d.groupby("lang"):
        tgt = "ko" if lang == "en" else "en"
        # WER / CER on normalised text (no case, punctuation; no spaces for Korean), see textnorm.py
        hyp = [normalize(t, lang) for t in g["asr"]]
        ref = [normalize(t, lang) for t in g["ref_asr"]]
        out[f"asr_{'wer' if lang == 'en' else 'cer'}_{lang}"] = (
            jiwer.wer(ref, hyp) if lang == "en" else jiwer.cer(ref, hyp))
        # BLEU / chrF on raw text (sacrebleu tokenises itself; punctuation is part of a good translation)
        tok = "char" if tgt == "ko" else "13a"
        out[f"bleu_{lang}2{tgt}"] = sacrebleu.corpus_bleu(g["mt"].tolist(), [g["ref_mt"].tolist()],
                                                          tokenize=tok).score
        out[f"chrf_{lang}2{tgt}"] = sacrebleu.corpus_chrf(g["mt"].tolist(), [g["ref_mt"].tolist()]).score
    return out


def stats(row: dict, name: str, values: pd.Series) -> None:
    """Same summary as Lab 7's benchmark.py (mean / p50 / max) plus p95, in milliseconds."""
    v = values.dropna().astype(float)
    if v.empty:
        return
    row[f"{name}_mean"], row[f"{name}_p50"] = float(v.mean()), float(v.median())
    row[f"{name}_p95"], row[f"{name}_max"] = float(np.percentile(v, 95)), float(v.max())


def summarize(run: Path) -> dict:
    df, info = load_run(run)
    df = df.sort_values("t_vad_end").reset_index(drop=True)
    ms = 1000.0
    # records written before t_tts_start existed: fall back to the end of MT
    tts_start = df.t_tts_start.where(df.t_tts_start > 0, df.t_mt_end) if "t_tts_start" in df else df.t_mt_end
    lat = {
        "caption_ms": (df.t_mt_end - df.t_vad_end) * ms,      # end of speech -> first caption
        "audio_ms": (df.t_first_audio - df.t_vad_end) * ms,   # end of speech -> first audio (TTFA)
        "queue_ms": (df.t_asr_start - df.t_vad_end) * ms,     # waiting in the queue (Lab 7 queue_ms)
        "asr_ms": (df.t_asr_end - df.t_asr_start) * ms,
        "mt_ms": (df.t_mt_end - df.t_asr_end) * ms,
        "tts_ms": (df.t_tts_end - tts_start) * ms,
        "vad_ms": df.get("vad_s", pd.Series(dtype=float)) * ms,
        "net_ms": (df.get("cloud_roundtrip_s", pd.Series(dtype=float))
                   - df.get("cloud_server_s", pd.Series(dtype=float))) * ms,
        "asr_encoder_ms": df.get("asr_encoder_s", pd.Series(dtype=float)) * ms,
        "asr_decoder_ms": df.get("asr_decoder_s", pd.Series(dtype=float)) * ms,
    }
    row = {"config": info["config"]["name"], "run": run.name, "n": len(df),
           # isolated: latency without queueing; back-to-back: throughput (utt_per_min) under continuous speech
           "mode": "back-to-back" if info["args"].get("back_to_back") else "isolated",
           "min_silence_ms": info["config"]["vad"].get("min_silence_ms")}
    for k, s in lat.items():
        stats(row, k, s)
    if "vad_frames" in df and df.vad_frames.sum() > 0:
        # per-frame VAD cost: must stay far below the 32 ms of audio in a frame to keep up with real time
        row["vad_frame_ms"] = float(df.vad_s.sum() / df.vad_frames.sum() * ms)

    # perceived latency: from the REAL end of speech (includes the VAD silence wait), realtime pace only.
    # One value per FLEURS sentence, on its last VAD segment (the one closed after the last word).
    m = pd.json_normalize(df["meta"])
    if info["args"].get("pace") == "realtime" and "t_speech_end" in m:
        d = pd.concat([df[["t_vad_end", "t_mt_end", "t_first_audio"]], m[["fleurs_uid", "t_speech_end"]]], axis=1)
        last = d.dropna(subset=["t_speech_end"]).sort_values("t_vad_end").groupby("fleurs_uid").tail(1)
        stats(row, "perceived_caption_ms", (last.t_mt_end - last.t_speech_end) * ms)
        stats(row, "perceived_audio_ms", (last.t_first_audio - last.t_speech_end) * ms)
        stats(row, "vad_wait_ms", (last.t_vad_end - last.t_speech_end) * ms)
    if "fleurs_uid" in m:
        # > 1 means the VAD cut sentences into pieces (too short a min_silence_ms)
        row["segments_per_sentence"] = float(m.groupby("fleurs_uid").size().mean())

    # decoder throughput in tokens/s (Labs 7-8): autoregressive decoding is memory-bound at batch 1
    edge = df.route == "edge"
    asr_dec = df.asr_decoder_s.where(df.asr_decoder_s.notna(), df.t_asr_end - df.t_asr_start)
    if "asr_tokens" in df and df.asr_tokens[edge].notna().any():
        row["asr_tokens_per_s"] = float(df.asr_tokens[edge].sum() / asr_dec[edge].sum())
    if "mt_tokens" in df and df.mt_tokens[edge].notna().any():
        row["mt_tokens_per_s"] = float(df.mt_tokens[edge].sum() / (df.t_mt_end - df.t_asr_end)[edge].sum())

    # cold start vs steady state (Lab 6): first utterance vs median of the others
    if len(df) > 1:
        row["first_audio_ms"] = float(lat["audio_ms"].iloc[0])
        row["steady_audio_ms_p50"] = float(lat["audio_ms"].iloc[1:].median())

    busy = (lat["asr_ms"].fillna(0) + lat["mt_ms"].fillna(0) + lat["tts_ms"].fillna(0)
            + lat["vad_ms"].fillna(0)).sum() / ms
    row["rtf"] = float(busy / df.duration_s.sum())
    row["utt_per_min"] = 60 * len(df) / info["wall_s"]
    for k in ("peak_rss_mb", "cpu_mean_pct", "temp_start_c", "temp_max_c"):
        row[k] = info.get(k)
    row["load_s"] = info.get("load_s", {}).get("total")
    row["offload_ratio"] = float((~edge).mean())
    if "route_reason" in df:
        for reason, n in df.route_reason.dropna().value_counts().items():
            row[f"offload_{reason}"] = int(n)
    try:
        row.update(quality(df))
    except ImportError:
        pass
    return row


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+", type=Path)
    ap.add_argument("--csv", type=Path, default=Path("results/summary.csv"))
    ap.add_argument("--plot", type=Path)
    args = ap.parse_args()

    table = pd.DataFrame([summarize(r) for r in args.runs])
    args.csv.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(args.csv, index=False)
    with pd.option_context("display.max_columns", None, "display.max_rows", None, "display.width", 200,
                           "display.precision", 3):
        print(table.set_index(["config", "run"]).T)

    if args.plot:
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots(figsize=(7, 4))
        x = np.arange(len(table))
        for i, (k, label) in enumerate([("caption_ms", "first caption"), ("audio_ms", "first audio")]):
            ax.bar(x + (i - 0.5) * 0.38, table[f"{k}_p50"], 0.38, label=f"{label} (p50)",
                   yerr=[np.zeros(len(table)), table[f"{k}_p95"] - table[f"{k}_p50"]], capsize=3)
        ax.set_xticks(x, table.config)
        ax.set_ylabel("latency after end of speech (ms)")
        ax.set_title("End-to-end latency, whiskers up to p95")
        ax.legend()
        fig.tight_layout()
        fig.savefig(args.plot, dpi=150)
        print("saved", args.plot)


if __name__ == "__main__":
    main()
