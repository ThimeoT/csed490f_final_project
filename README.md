# csed490f_final_project
Real-Time Hybrid Edge/Cloud Speech Translator on Raspberry Pi 5 (EN ⇄ KO) — CSED490F, Team 5.

Browser mic → **Silero VAD** → **Whisper ASR** → **NLLB-200 MT** → **Piper TTS** → captions + audio in the browser.
Runs on a Raspberry Pi 5 (+ Hailo-8L), with an optional cloud tier (Vast.ai RTX 4090) reached over an SSH tunnel.

**New to the project? Start with [docs/overview.md](docs/overview.md)** (what is built, how to run it, remaining steps).

## Architecture: three machines
```
 LAPTOP (client)            RASPBERRY PI 5 (edge tier)              VAST.AI INSTANCE (cloud tier, S3 only)
 browser: mic, captions,    MAIN SERVER: edge_server.py :8000       cloud/cloud_server.py :8001 (127.0.0.1)
 speaker; computes nothing  VAD -> ASR -> MT -> TTS + router        Whisper-large-v3-turbo + NLLB-3.3B, FP16
        |  WebSocket                   |  HTTP through the SSH tunnel opened by the Pi
        +------------------------------+------------------------------------------+
   ssh -L 8000 (by hand, demo only)      tunnel opened automatically (section `cloud` of the YAML)
```
- The **Pi is the main server**: it runs the whole pipeline in every condition, and always does the TTS.
- The **cloud tier is only an assistant** of the Pi in S3: it receives audio from the Pi and returns text +
  translation. It never talks to the laptop.
- **Benchmarks run on the Pi alone** (`bench/run_bench.py` replays FLEURS files instead of the microphone).

## Compared conditions
| Condition | Config | What changes |
|---|---|---|
| **C1 – Baseline (S0)** | `configs/s0_baseline.yaml` | PyTorch FP32 eager, beam 5, sequential, Pi CPU only |
| **C2 – Optimised edge (S1+S2)** | `configs/s2_npu.yaml` | INT8 (faster-whisper, CTranslate2), greedy, Whisper encoder on Hailo-8L, async pipeline |
| **C3 – Hybrid edge/cloud (S3)** | `configs/s3_hybrid.yaml` | C2 + router offloading long / low-confidence utterances to the RTX 4090 |

`configs/s1_int8.yaml` (S1 alone) is used for the ablations: one optimisation removed at a time with
`--set` (e.g. `--set asr.beam_size=5 --set mt.beam_size=5`, `--set asr.compute_type=float32`), as the
proposal asks to measure each S1 component in isolation.

## Layout
```
src/translator/      pipeline package
  stages/            one interface per stage (base.py) + backends, selected by `backend:` in the YAML;
                     whisper_ct2.py = Whisper encoder / decoder split, decoder shared by S1 and S2
  pipeline.py        sequential (S0/S1) and async producer-consumer (S2/S3) execution
  router.py          S3 routing rules (duration, queue depth, ASR confidence, RTT)
  edge_server.py     edge server: FastAPI + WebSocket server of the Pi
  cloud_link.py      SSH tunnel Pi -> Vast.ai, opened / watched / closed automatically
client/              browser page (mic capture, captions, audio playback, cloud badge)
cloud/               cloud tier: cloud_server.py + setup.sh / start.sh, copied to the instance by scripts/cloud.py
bench/               run_bench.py (replay FLEURS) + analyze.py (tables, plots)
scripts/             model setup, FLEURS download, cloud.py (up / status / down of the Vast.ai instance)
configs/             one YAML per condition
results/             benchmark outputs (raw records are not versioned)
docs/plan.md         action plan
```

## Setup
On the Pi (Raspberry Pi OS 64-bit, as in Labs 6-7). HailoRT 4.20 (`hailort`, `python3-hailort`, `hailofw`,
`hailo-dkms`) is already installed and held from Lab 6: do **not** `apt install hailo-all`, which pulls another
version. Check it with `hailortcli fw-control identify` (expect HAILO8L, 4.20.0). Whisper encoder for the Hailo-8L
(S2): `python scripts/setup_models.py hailo` (Hailo's `base-whisper-encoder-5s_h8l.hef`, 5 s input).
```bash
./run.sh                                      # creates .venv (--system-site-packages, numpy<2), installs, starts the server
```
- The venv must see the system `hailo_platform`, hence `--system-site-packages`. As in Lab 6's `hailo-venv`,
  the HailoRT bindings need `numpy<2` (extra `hailo`). Do not reuse `~/hailo-venv` itself (it pins `torch==2.4.1`).
- `run.sh` installs every extra used on the Pi (`s0,s1,hailo,eval,dev`: torch for the baseline and pytest included).

On the laptop (development, model conversion, analysis):
```bash
uv venv --python 3.11 .venv && uv pip install -e ".[s1,convert,eval,dev]"
python scripts/setup_models.py piper silero   # TTS voices + VAD
python scripts/setup_models.py nllb-ct2       # NLLB -> CTranslate2 INT8, then copy models/ct2 to the Pi
python scripts/download_fleurs.py --n 50      # evaluation set
pytest && python scripts/smoke_e2e.py configs/s1_int8.yaml
```

## Run
```bash
# live demo on the Pi; from the laptop: ssh -L 8000:localhost:8000 pi@raspberrypi.local, then open http://localhost:8000
./run.sh configs/s2_npu.yaml

# benchmark + comparison
python bench/run_bench.py configs/s0_baseline.yaml                 # latency: isolated sentences (no queueing)
python bench/run_bench.py configs/s2_npu.yaml --back-to-back --gap 0.3   # continuous speech (throughput)
python bench/run_bench.py configs/s1_int8.yaml --no-warmup --tag cold   # cold start
python bench/run_bench.py configs/s1_int8.yaml --profile --tag prof     # ORT per-operator breakdown (TTS)
for ms in 300 500 800; do python bench/run_bench.py configs/s1_int8.yaml --min-silence-ms $ms; done   # VAD ablation
python bench/run_bench.py configs/s1_int8.yaml --set asr.beam_size=5 --set mt.beam_size=5        # S1 ablation: greedy -> beam 5
python bench/run_bench.py configs/s1_int8.yaml --set asr.compute_type=float32 --set mt.compute_type=float32   # INT8 -> FP32
python bench/analyze.py results/s0_baseline/<run> results/s2_npu/<run> results/s3_hybrid/<run> --plot results/latency.png
```
Switching condition = switching the YAML file; nothing else changes.

## Cloud tier session (S3)
Renting is done by hand; everything else is one command each, with step-by-step feedback.
```bash
# 0. once: pip install -e ".[cloud]"  and  vastai set api-key <YOUR_KEY>   (vast.ai > Account > API Keys)
# 1. rent an RTX 4090 on vast.ai by hand (NVIDIA CUDA template, 64 GB disk, your SSH key added, as in Lab 9)
python scripts/cloud.py up        # 2. finds the instance, writes .env, installs + starts the cloud server
python bench/run_bench.py configs/s3_hybrid.yaml   # 3. on the Pi: the SSH tunnel opens by itself
python scripts/cloud.py status    #    any time: instances + cost so far, tunnel, GPU / requests / idle time
python scripts/cloud.py down      # 4. destroys the instance and checks with Vast.ai that 0 instances are left
```
Feedback while running: the browser shows a `cloud: connected (74 ms)` / `cloud: unavailable, edge only`
badge and tags each caption `edge` or `cloud (reason)`; the Pi logs every tunnel event and every offloaded
utterance with its reason; S3 runs end with the routing summary and a billing reminder.

Safety nets against a forgotten instance: the reminder above, and the **idle auto-stop** (the instance
stops itself after 30 min without requests, `cloud.py up --idle-stop-min`). Stopping ends GPU billing
but storage is still billed: only `cloud.py down` (destroy) stops all billing. The vast.ai Instances page
remains the reference.
Laptop test of the whole cloud path without the Pi: `configs/s3_laptop.yaml` (S1 backends + router + cloud).

## Measurements
| Metric | Definition | Same as |
|---|---|---|
| `caption_ms`, `audio_ms` | end of speech (VAD trigger) → first translated caption / first playable audio chunk; mean, p50, p95, max | TTFT of Lab 7 (time to first output) |
| `perceived_caption_ms`, `perceived_audio_ms` | **real** end of speech (last voiced sample of the WAV) → first caption / audio; includes `vad_wait_ms` (the VAD silence wait, ≈ `min_silence_ms`). Realtime pace only | what the user actually waits |
| `segments_per_sentence` | VAD segments per FLEURS sentence (> 1 = sentence cut by a pause) | — |
| `queue_ms` | end of speech → start of ASR (waiting in the queue) | `queue_ms` of Lab 7 |
| `vad_ms`, `vad_frame_ms` | VAD compute per utterance / per 32 ms frame | — |
| `asr_ms`, `mt_ms`, `tts_ms`, `asr_encoder_ms`, `asr_decoder_ms` | per-stage latency (encoder / decoder in S0, S1 and S2; `tts_ms` from the start of the TTS worker, without the async queue wait) | — |
| `net_ms` | offloaded utterances: round trip − cloud compute = network transfer (RTT + serialization) | — |
| `asr_tokens_per_s`, `mt_tokens_per_s` | generated tokens / decoding time | `tokens_per_s` of Labs 7-8 |
| `rtf`, `utt_per_min` | compute time (VAD + ASR + MT + TTS) / audio duration; utterances per minute (warm-up excluded) | FPS / req/s of Labs 6-7 |
| `first_audio_ms` vs `steady_audio_ms_p50`, `load_s` | cold start vs steady state; model load time | Lab 6 (first iterations), Lab 8 (load time) |
| `peak_rss_mb`, `cpu_mean_pct`, `temp_start_c`, `temp_max_c` | peak memory of the process; mean CPU load and SoC temperature during the measured part (S2's expected lower CPU / thermal load) | — |
| ORT op breakdown (`--profile`) | time per ONNX operator | Lab 6 `onnx_bench_profile.py` |
| WER (EN) / CER (KO), BLEU / chrF | ASR and translation quality on FLEURS references. WER/CER on normalised text (lowercase, no punctuation, no spaces for KO: `src/translator/textnorm.py`); BLEU/chrF on raw text | quality check, like hit@k in Lab 7 |
| `offload_ratio`, `net_rtt_ms` | share of utterances sent to the 4090; network RTT | — |

## Design choices (and why)
| Choice | Reason |
|---|---|
| One interface per stage, backend chosen in YAML | Same pipeline and same benchmark for every condition → fair comparison, one change at a time for ablations. |
| FastAPI + WebSocket, single worker, warm-up in `lifespan` | Same structure as Lab 7. WebSocket: audio streams up, captions + audio chunks stream down. Warm-up avoids the cold start on the first sentence. |
| Bounded queue, `busy` message when full | Lab 7's load control (429): the Pi cannot fall behind indefinitely. |
| Silero VAD in ONNX without torch | Tiny model (32 ms frames); keeps torch off the Pi for S1-S3. |
| faster-whisper / CTranslate2 INT8, greedy | Batch-1 autoregressive decoding is memory-bound on the Pi CPU: INT8 weights reduce DRAM traffic. |
| Same decoding limits in every backend (`base.py`) | Output length capped relative to the input + no repeated 4-gram: greedy loops ("이봐, 이봐, ...") otherwise cost seconds and distort p95; identical in all conditions to keep the comparison fair. |
| Whisper encoder on Hailo-8L (Lab 6 HailoRT API) | The encoder is compute-dense and fixed-size → fits the NPU; the decoder stays on CPU and is the same CTranslate2 INT8 decoder as S1, so only the encoder changes between S1 and S2. |
| Piper (piper1-gpl) for EN and KO | Lightweight VITS voices in ONNX, sentence-by-sentence output → early first audio chunk. |
| Cloud tier reached through an SSH tunnel opened by the Pi | Same access as Labs 8-9 on Vast.ai; the cloud server listens on 127.0.0.1 only, nothing exposed publicly. |
| Instance address in `.env`, written by `cloud.py up` | It changes at every rental; YAML files stay identical and no address goes to git. |
| `cloud.py down` checks the instance list after destroying | Credits are limited: billing must be verifiably stopped. |
| Replay of FLEURS WAV files through the real VAD and queues | Reproducible latency measurements that include queueing, without a microphone. |
