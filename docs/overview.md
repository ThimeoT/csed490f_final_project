# Project overview for the team

What is in this repository, how it works, how to run it, and what is left to do.
The project follows our proposal (`Final_project_proposal_5.pdf`): a live English ⇄ Korean speech translator
running on the Raspberry Pi 5, compared across optimization stages on the same hardware.

---

## 1. What the system does

The user speaks into a browser on the laptop. The Raspberry Pi:

1. **Detects the end of the sentence** (voice activity detection, Silero model). After 500 milliseconds of
   silence, the sentence is considered finished and the latency clock starts.
2. **Transcribes the speech into text** (automatic speech recognition, Whisper model). Whisper also detects
   the language, which gives the translation direction.
3. **Translates the text** (machine translation, NLLB-200 model, "No Language Left Behind" by Meta).
4. **Speaks the translation** (text-to-speech, Piper with one English voice and one Korean voice:
   `en_US-lessac-medium`, `ko_KR-kss-medium`).

The browser shows the transcription and the translation as captions and plays the synthesized audio.
All models are pretrained; nothing is trained.

## 2. The three machines

```
 LAPTOP (client)              RASPBERRY PI 5 (edge tier, main server)      VAST.AI INSTANCE (cloud tier)
 browser: microphone,         src/translator/edge_server.py, port 8000     cloud/cloud_server.py, port 8001
 captions, speaker            runs the whole pipeline + the router         RTX 4090: Whisper-large-v3-turbo
 computes nothing                                                          + NLLB-3.3B, 16-bit floats
        |  WebSocket                       |  HTTP through an SSH tunnel opened by the Pi
        +----------------------------------+------------------------------------------+
```

- **The Raspberry Pi is the main server** in every condition. It always produces the synthesized speech.
- **The cloud tier only assists the Pi** in condition C3: the Pi sends it some sentences (audio) and receives
  text and translation back. The cloud tier never talks to the laptop. It listens on `127.0.0.1` only,
  so it is reachable only through the SSH tunnel.
- **Benchmarks run on the Pi alone**: recorded FLEURS audio files replace the microphone.

## 3. Compared conditions

Switching condition = switching the YAML file in `configs/`. The pipeline, the voice activity detection and
the measurements are identical in all conditions, so the comparison is fair.

| Condition | File | Content |
|---|---|---|
| **C1, baseline (stage S0)** | `s0_baseline.yaml` | PyTorch, 32-bit floats, beam search with 5 candidates, one sentence at a time, Pi processor only |
| *Stage S1 alone (ablations)* | `s1_int8.yaml` | 8-bit integer weights (faster-whisper and CTranslate2 engines), greedy decoding (1 candidate) |
| **C2, optimized edge (S1 + S2)** | `s2_npu.yaml` | S1 + Whisper encoder on the Hailo-8L neural processing unit + asynchronous pipeline |
| **C3, hybrid edge/cloud (S3)** | `s3_hybrid.yaml` | C2 + router sending some sentences to the RTX 4090 |
| *Laptop test only* | `s3_laptop.yaml` | S1 + router + cloud tier, to test the cloud path without the Pi |

Why these optimizations:
- **8-bit integer weights**: with one sentence at a time, the decoder spends most of its time reading weights
  from memory (memory-bound). Weights four times smaller mean less memory traffic.
- **Greedy decoding** instead of beam search: about five times less decoder work, usually a small quality loss.
- **Encoder on the neural processing unit**: the Whisper encoder is one large, fixed-size computation
  (a log-mel spectrogram, an image of the sound: 80 frequency bands × 100 columns per second), which fits the
  Hailo chip. The decoder produces one token at a time with growing sizes, so it stays on the processor.
  The Hailo chip runs a model compiled to a `.hef` file (Hailo Executable Format), as in Lab 6.
- **Asynchronous pipeline**: each stage has its own queue, so sentence 2 is transcribed while sentence 1 is
  spoken. It does not reduce the latency of an isolated sentence; it reduces waiting under continuous speech.
- **Router (S3)**: sends a sentence to the cloud tier if it is long (> 6 s), if the Pi has a backlog
  (> 2 sentences waiting), or if the Pi's transcription confidence is low; only when the network round trip
  is below 300 milliseconds. If the cloud tier fails, the sentence is processed on the Pi.

## 4. Repository map

```
src/translator/
  stages/            one interface per stage (base.py) and its implementations ("backends"),
                     chosen by the `backend:` field of the YAML file (registry.py)
    vad_silero.py      voice activity detection (ONNX Runtime) + sentence segmentation
    asr_hf.py          Whisper with PyTorch (S0)       asr_faster_whisper.py  Whisper with CTranslate2 (S1)
    asr_hailo.py       Whisper encoder on Hailo + CPU decoder of whisper_ct2.py (S2)
    whisper_ct2.py     Whisper encoder / decoder split (CTranslate2), decoder shared by S1 and S2
    mt_hf.py           NLLB with PyTorch (S0)          mt_ct2.py              NLLB with CTranslate2 (S1)
    tts_piper.py       Piper, English and Korean       cloud.py               client of the cloud tier
  pipeline.py        sequential and asynchronous execution, routing to the cloud tier
  router.py          S3 routing rules and network round-trip probe
  cloud_link.py      SSH tunnel Pi -> Vast.ai: opened, watched, restarted, closed automatically
  edge_server.py     FastAPI + WebSocket server of the Pi (structure of Lab 7)
  config.py          YAML loading, `${VARIABLE}` values read from the untracked `.env` file
  records.py         one measurement record per sentence (JSON lines)
  textnorm.py        text normalization before computing error rates
client/              browser page: microphone, captions, audio playback, cloud status badge
cloud/               cloud tier: server, setup.sh (installation), start.sh (start in a tmux session)
bench/run_bench.py   replays FLEURS files through the real pipeline and records timings
bench/analyze.py     builds the comparison table and plots from one or several runs
scripts/             setup_models.py, download_fleurs.py, cloud.py (cloud instance), smoke_e2e.py
tests/               23 tests; the Piper and VAD tests are skipped until the models are downloaded
run.sh               starts the edge server on the Pi
```

## 5. Measurements

`bench/run_bench.py` feeds the audio to the voice activity detection at real speed, through the same queues
as the live server. `bench/analyze.py` reports (latencies in milliseconds: mean, median, 95th percentile, maximum):

| Metric | Meaning |
|---|---|
| `caption_ms`, `audio_ms` | end of speech detected → first translated caption / first audio chunk |
| `perceived_caption_ms`, `perceived_audio_ms` | real end of speech → same; includes the 500 milliseconds of silence waiting (`vad_wait_ms`) |
| `queue_ms` | time a sentence waits before transcription starts (Lab 7 metric) |
| `vad_ms`, `vad_frame_ms` | voice activity detection compute, per sentence and per 32 ms frame |
| `asr_ms`, `mt_ms`, `tts_ms`, encoder / decoder times | per-stage latency (encoder / decoder in S0, S1 and S2) |
| `net_ms` | sentences sent to the cloud tier: round trip minus cloud compute = network transfer |
| `asr_tokens_per_s`, `mt_tokens_per_s` | decoder speed (Labs 7 and 8 metric) |
| `rtf`, `utt_per_min` | real-time factor (compute time / audio duration), sentences per minute (warm-up excluded) |
| `first_audio_ms` vs `steady_audio_ms_p50`, `load_s` | cold start vs steady state (Lab 6), model load time (Lab 8) |
| `peak_rss_mb`, `cpu_mean_pct`, `temp_max_c` | peak memory of the process, mean processor load, Pi temperature |
| word error rate (English), character error rate (Korean) | transcription quality against FLEURS references, after normalization (lowercase, no punctuation, no spaces in Korean) |
| BLEU, chrF | translation quality against FLEURS references |
| `offload_ratio`, `offload_<reason>` | share of sentences sent to the cloud tier, and why |
| ONNX Runtime operator breakdown (`--profile`) | time per operator of the speech synthesis model (Lab 6 method) |

Two scenarios: by default each sentence is fed only once the previous one is processed (latency without
queueing); `--back-to-back --gap 0.3` feeds them continuously (throughput, async overlap).
Useful options: `--pace realtime|fast`, `--gap` (silence after each sentence), `--no-warmup` (cold start), `--min-silence-ms` (ablation 300 / 500 / 800),
`--oracle-vad` (skip voice activity detection), `--set KEY=VALUE` (change one config field, for the S1
ablations, e.g. `--set asr.beam_size=5`), `--tag` (name of the run folder).

## 6. How to run

Laptop (development, model conversion, analysis), Python 3.11:
```bash
uv venv --python 3.11 .venv && uv pip install -e ".[s1,convert,eval,dev,cloud]"
python scripts/setup_models.py piper silero nllb-ct2    # voices, voice activity model, NLLB in 8-bit integers
pytest
python scripts/smoke_e2e.py configs/s1_int8.yaml        # end-to-end test without microphone
```

Raspberry Pi (Raspberry Pi OS 64-bit, Python 3.11):
```bash
hailortcli fw-control identify      # HailoRT 4.20 from Lab 6 (do not install hailo-all)
./run.sh configs/s2_npu.yaml        # creates .venv (sees the system Hailo package, numpy<2), starts the server
# from the laptop: ssh -L 8000:localhost:8000 pi@raspberrypi.local, then open http://localhost:8000
python bench/run_bench.py configs/s0_baseline.yaml
python bench/analyze.py results/s0_baseline/<run> results/s2_npu/<run> --plot results/latency.png
```

Cloud tier session (condition C3). **Renting is done by hand on vast.ai**; the rest is one command each:
```bash
vastai set api-key <YOUR_KEY>          # once
# rent an RTX 4090 on vast.ai (NVIDIA CUDA template, 64 GB disk, your SSH key added, as in Lab 9)
python scripts/cloud.py up             # finds the instance, writes .env, installs and starts the cloud server
python bench/run_bench.py configs/s3_hybrid.yaml    # on the Pi: the SSH tunnel opens by itself
python scripts/cloud.py status         # instances and cost so far, tunnel, GPU, requests, idle time
python scripts/cloud.py down           # destroys the instance, then checks with Vast.ai that none is left
```
Safety nets: a billing reminder at the end of every cloud run, and the instance stops itself after
30 minutes without requests. Stopping ends GPU billing but not storage billing: only `cloud.py down`
(destroy) stops everything. The vast.ai Instances page remains the reference.

## 7. Current status

| Part | Status |
|---|---|
| Voice activity detection, transcription (S0, S1), translation (S0, S1), Piper speech synthesis, sequential pipeline | written and tested end to end on the laptop |
| Benchmark, analysis, quality metrics, profiling, perceived latency | written and tested on the laptop with 6 synthetic sentences |
| Router, cloud client, routing reasons, fallback to the Pi | tested on the laptop with a fake cloud server |
| Asynchronous pipeline | tested through the laptop cloud test only |
| Edge server + browser page, `run.sh`, spoken-language selector | used live on the Pi with a real microphone (S1, S2, S3) |
| Cloud server, `cloud.py up` (manual mode `--host/--port` for a team instance), SSH tunnel, idle auto-stop | run on two Vast.ai RTX 4090 instances; NLLB-3.3B computed in `int8_float16` (plain float16 produced empty translations) |
| `download_fleurs.py` | run on the Pi: 50 EN + 50 KO sentences |
| Raspberry Pi install (`run.sh`, CPU build of torch, HailoRT 4.20), live demo through the SSH tunnel | done |
| Test tour (`scripts/dry_run.sh`): tests, smoke test, S0, S1, S1 back-to-back, S1 beam 5 on 2+2 FLEURS sentences | done on the Pi |
| Hailo backend (S2) | runs on the Pi with Hailo's `base-whisper-encoder-5s_h8l.hef` (`setup_models.py hailo`); short benchmark done |
| Final tour (50 FLEURS sentences, 25 EN + 25 KO) | done on the Pi: S0-S3 isolated and back-to-back, S1 ablations, cold start, profiling; S3 on two networks (`results/`) |

Final tour on the Pi (50 FLEURS sentences, 70 segments, isolated sentences, medians; `results/final_summary.csv`,
`results/s3_wifi_compare.csv`). "S3 slow" = Pi behind the laptop's Wi-Fi share (~100 KB/s up, 400 ms RTT),
"S3 fast" = Pi directly on a faster Wi-Fi (1-8 MB/s up, 31 ms RTT), same code:

| | S0 | S1 | S2 | S3 slow | S3 fast |
|---|---|---|---|---|---|
| end of speech → caption | 38.3 s | 7.3 s | 5.9 s | 6.5 s | **1.1 s** |
| p95 | 69.2 s | 12.2 s | 11.8 s | 20.9 s | 6.0 s |
| sent to the cloud | | | | 36 % | 57 % |
| peak RAM | 5.4 GB | 2.5 GB | 2.6 GB | 2.6 GB | 2.6 GB |
| WER EN / CER KO | 10.7 / 12.5 % | 10.6 / 15.6 % | 22.4 / 28.9 % | 18.8 / 18.1 % | 10.7 / 9.4 % |
| BLEU EN→KO / KO→EN | 35.9 / 18.9 | 34.7 / 15.9 | 30.0 / 13.8 | 31.9 / 18.7 | 33.7 / 23.1 |

Earlier test tour on the Pi (2 EN + 2 KO FLEURS sentences of 6–13 s, isolated sentences, p50):

| | S0 | S1 | S2 |
|---|---|---|---|
| end of speech → caption | 39.7 s | 8.0 s | 5.8 s |
| ASR encoder / decoder | 1.41 / 7.25 s | 1.25 / 1.16 s | **0.13** / 0.77 s |
| translation | 30.9 s | 5.5 s | 4.9 s |
| peak RAM | 5.0 GB | 2.2 GB | 2.3 GB |
| WER EN / CER KO | 2.4 % / 1.3 % | 2.4 % / 1.3 % | 7.3 % / 10 % |

S2 notes. The Hailo encoder is ~10x faster than the CPU encoder, and the CPU decoder is also faster (its
cross-attention reads 250 frames per 5 s window instead of 1500 for 30 s). The price is accuracy: the HEF has
a fixed 5 s input, so longer sentences are cut into windows (at the quietest point near each boundary, with
the previous window's text as decoder context, a re-decode with repetition penalty 1.5 when a window loops,
and silent trailing windows skipped). A diagnostic with the CPU encoder on the same 5 s windows shows that the
windowing alone causes the word cuts, and the INT8 quantization of the encoder adds repetition loops.
Translation (NLLB-600M) is now the bottleneck (~70-85 % of the latency).

## 8. Remaining steps

1. **Download the evaluation set**: `python scripts/download_fleurs.py --n 50`, check that the file layout
   assumption holds and that 50 English + 50 Korean sentences are produced.
2. **Feasibility on the Raspberry Pi** (phase P1), results to write in `docs/feasibility.md`:
   - install with `run.sh`; check that `hailo_platform` imports in the virtual environment with `numpy<2`
     and that faster-whisper / CTranslate2 still work;
   - run `smoke_e2e.py` with `s1_int8.yaml`, then with `s0_baseline.yaml` (check memory: about 2.8 GB of weights);
   - listen to the Korean Piper voice on translated sentences (fallback: `facebook/mms-tts-kor`);
   - get the Whisper encoder `.hef` for Hailo-8L from Hailo's examples (`hailo-apps`, speech recognition)
     and note its exact input shape;
   - test the live demo in the browser through `ssh -L 8000:localhost:8000`.
3. **Baseline C1** (phase P2): full benchmark of `s0_baseline.yaml` on the Pi.
4. **S1 and ablations** (phase P3): `s1_int8.yaml`, then one change at a time with `--set` (beam 5,
   32-bit floats), `--min-silence-ms 300/500/800`, cold start; choose the silence value kept for all conditions.
5. **Hailo backend** (phase P4): done on a short run (`python scripts/setup_models.py hailo`); full
   `s2_npu.yaml` run (condition C2), including continuous speech (`--back-to-back --gap 0.3`).
6. **Cloud tier** (phase P5): first real `cloud.py up` (check CUDA libraries, NLLB-3.3B conversion, idle
   auto-stop with `CONTAINER_ID` / `CONTAINER_API_KEY`), then `s3_hybrid.yaml` (condition C3); tune the router
   thresholds on a held-out part of the sentences; always finish with `cloud.py down`.
7. **Final evaluation** (phase P6): final runs C1 / C2 / C3 on the same sentences and hardware (note the Pi
   temperature, cooler on), comparison table and plots with `analyze.py`, report, slides, live demo.
8. *Optional* (stage S4): streaming transcription and translation before the end of the sentence, the only
   way to go below the floor set by the silence waiting and the first synthesized audio chunk.
