#!/usr/bin/env bash
# Test tour ("dry run") on the Raspberry Pi: the whole measurement protocol in a short version
# (a few FLEURS sentences per condition) to check that everything works before the real runs.
# Nothing here is a result for the report: run folders end with "-dry".
#
#   source .venv/bin/activate && bash scripts/dry_run.sh            # 2 EN + 2 KO sentences per condition
#   N=4 bash scripts/dry_run.sh                                      # 4 + 4
#
# S2 runs only if models/hailo/whisper_base_encoder.hef exists; S3 only if the cloud tier answers
# (tunnel or VAST_HOST in .env, after `python scripts/cloud.py up`).
set -u
cd "$(dirname "$0")/.."
N="${N:-2}"
OK="\033[32mOK\033[0m"; KO="\033[31mFAILED\033[0m"; SKIP="\033[33mSKIPPED\033[0m"
declare -A STATUS
RUNS=()

step() { echo; echo -e "\033[1m=== $1\033[0m"; }
latest_run() { ls -td results/"$1"/*-dry* 2>/dev/null | head -n 1; }
bench() {   # bench <name> <config> [extra args...]
  local name="$1" cfg="$2"; shift 2
  step "$name: python bench/run_bench.py $cfg --limit $N $*"
  local c; c="$(basename "$cfg" .yaml)"
  python bench/run_bench.py "$cfg" --limit "$N" --tag dry "$@" 2>&1 | grep -v -i "warning" | tail -n 4
  local rc="${PIPESTATUS[0]}" r; r="$(latest_run "$c")"
  if [ "$rc" -eq 0 ] && [ -n "$r" ] && [ -s "$r/records.jsonl" ]; then STATUS[$name]=$OK; RUNS+=("$r"); return; fi
  STATUS[$name]=$KO
}

step "0. Environment"
python - <<'EOF'
import sys, numpy, importlib
print("python", sys.version.split()[0], "| numpy", numpy.__version__, "(must be < 2 for HailoRT)")
# torch first, as in translator/__init__.py (loading CTranslate2's OpenBLAS first breaks torch on aarch64)
for m in ("torch", "onnxruntime", "faster_whisper", "ctranslate2", "piper", "jiwer", "sacrebleu"):
    try:
        mod = importlib.import_module(m); print(f"  {m:15s} {getattr(mod, '__version__', 'ok')}")
    except Exception as e:
        print(f"  {m:15s} MISSING ({e.__class__.__name__})")
try:
    import hailo_platform; print("  hailo_platform ", hailo_platform.__version__)
except Exception as e:
    print("  hailo_platform  MISSING (S2/S3 impossible):", e)
EOF
command -v hailortcli >/dev/null && hailortcli fw-control identify 2>/dev/null | grep -a -E "Firmware Version|Device Architecture"
[ -f /sys/class/thermal/thermal_zone0/temp ] && echo "SoC temperature: $(( $(cat /sys/class/thermal/thermal_zone0/temp) / 1000 )) C"
free -m | awk 'NR==2 {print "RAM: " $7 " MB available of " $2 " MB"}'
for f in models/silero/silero_vad.onnx models/piper/en_US-lessac-medium.onnx models/piper/ko_KR-kss-medium.onnx \
         models/ct2/nllb-200-distilled-600M-int8/model.bin data/fleurs/manifest.jsonl; do
  [ -f "$f" ] && echo -e "  $OK  $f" || echo -e "  $KO  $f is missing (see README: Setup)"
done

step "1. Unit tests"
python -m pytest -q 2>&1 | tail -n 2; [ "${PIPESTATUS[0]}" -eq 0 ] && STATUS[tests]=$OK || STATUS[tests]=$KO

step "2. Smoke test S1 (synthetic sentence, no dataset)"
python scripts/smoke_e2e.py configs/s1_int8.yaml 2>&1 | grep -v -i warning
[ "${PIPESTATUS[0]}" -eq 0 ] && STATUS[smoke_s1]=$OK || STATUS[smoke_s1]=$KO

step "3. Short benchmarks"
bench s0_baseline configs/s0_baseline.yaml
bench s1_int8 configs/s1_int8.yaml
bench s1_b2b configs/s1_int8.yaml --back-to-back --gap 0.3
bench s1_beam5 configs/s1_int8.yaml --set asr.beam_size=5 --set mt.beam_size=5
if [ -f models/hailo/whisper_base_encoder.hef ]; then
  bench s2_npu configs/s2_npu.yaml
else
  STATUS[s2_npu]="$SKIP (no models/hailo/whisper_base_encoder.hef)"
fi
if python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8001/ping', timeout=3)" 2>/dev/null \
   || grep -qE "^VAST_HOST=.+" .env 2>/dev/null; then
  bench s3_hybrid configs/s3_hybrid.yaml
else
  STATUS[s3_hybrid]="$SKIP (cloud tier not started: python scripts/cloud.py up)"
fi

step "4. Analysis of the test runs"
if [ ${#RUNS[@]} -gt 0 ]; then
  python bench/analyze.py "${RUNS[@]}" --csv results/dry_summary.csv --plot results/dry_latency.png 2>&1 \
    | grep -v -i warning | grep -E "^(config|run|n |mode |queue_ms_p50|caption_ms_p50|audio_ms_p50|asr_encoder_ms_p50|asr_decoder_ms_p50|mt_ms_p50|tts_ms_p50|rtf|utt_per_min|peak_rss_mb|cpu_mean_pct|temp_max_c|asr_wer_en|asr_cer_ko|bleu_en2ko|bleu_ko2en|offload_ratio) "
fi

step "Summary"
for k in tests smoke_s1 s0_baseline s1_int8 s1_b2b s1_beam5 s2_npu s3_hybrid; do
  echo -e "  $(printf '%-12s' "$k") ${STATUS[$k]:-$KO}"
done
echo "Test runs: results/*/*-dry*  (delete them before the real tour: rm -rf results/*/*-dry* results/dry_*)"
