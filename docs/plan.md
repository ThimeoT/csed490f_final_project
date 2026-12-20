# Action plan

| Phase | Content | Done when |
|---|---|---|
| **P0** Scaffold | repo structure, configs, stage interfaces, server, client, bench | `pytest` passes on the laptop ✅ |
| **P1** Feasibility on the Pi | install deps on Pi OS 64-bit; Piper EN+KO latency; faster-whisper base INT8; NLLB-600M CT2 RAM; Hailo Whisper example (HEF, input size); SSH tunnel to Vast.ai | each backend runs on the Pi, numbers noted in `docs/feasibility.md` |
| **P2** Baseline S0 (C1) | HF Whisper-base + NLLB-600M FP32, beam 5, Piper; FLEURS set; bench + analyze | first full table for C1 |
| **P3** S1 INT8 + ablations | faster-whisper / CT2 INT8, greedy; one-change-at-a-time runs (`run_bench.py --set`) | ablation table (beam, precision, runtime, VAD `min_silence_ms` 300/500/800) |
| **P4** S2 NPU + async (C2) | `asr_hailo.py` (encoder HEF + CPU KV-cached decoder; runs on the Pi with `base-whisper-encoder-5s_h8l.hef`, 5 s windows), async pipeline | C2 table, encoder vs decoder timings, CPU load / temperature vs S1 |
| **P5** S3 hybrid (C3) | `cloud/cloud_server.py` on the 4090 (`scripts/cloud.py up`), automatic tunnel, router thresholds tuned on a held-out subset | C3 table, offload ratio, network overhead |
| **P6** Evaluation + report | final runs C1/C2/C3 (same set, same hardware), back-to-back throughput runs, plots, demo | report + slides |
| S4 (optional) | chunk-level streaming ASR / MT | only if time remains |

## Measurement protocol
- Same 50 EN + 50 KO FLEURS test sentences (parallel ids → references for both ASR and MT).
- Warm-up before each run; fan/cooler on. CPU load and SoC temperature are sampled by `run_bench.py`
  (`cpu_mean_pct`, `temp_start_c`, `temp_max_c`): start each run from a similar temperature.
- Two scenarios: isolated sentences (default: the next one is fed once the previous one is processed, so the
  latency contains no queueing, even for S0 whose RTF is > 1) and `--back-to-back --gap 0.3` (continuous
  speech: utterances / minute, queueing, async overlap). With `--gap` < `min_silence_ms`, consecutive sentences can be merged into one VAD segment unless the
  FLEURS file has enough trailing silence (check `segments_per_sentence` and the warnings).
- Latency clock starts at the VAD end-of-speech trigger; `--oracle-vad` isolates VAD errors if needed.
- Perceived latency (`--pace realtime`) starts at the real end of speech and adds the VAD silence wait:
  report both, the gap is the price of `min_silence_ms`.

## Open points to check in P1
- `hailo_platform` importable from `.venv` (created with `--system-site-packages`) with `numpy<2`,
  and `faster-whisper` / `ctranslate2` still working with that numpy.
- Hailo-8L Whisper: which sizes (tiny/base) and the fixed encoder input length.
- RAM of S0 on the Pi (Whisper-base + NLLB-600M in FP32 ≈ 2.8 GB of weights).
- Korean Piper voice quality on NLLB outputs (fallback: MMS-TTS `facebook/mms-tts-kor`).
