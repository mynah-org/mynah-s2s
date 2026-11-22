#!/bin/bash
# A fresh GPU machine from zero, end to end: the one-command installer (both profiles, both talkers, the recorded
# callers), the engine's tests, the hybrid-multi e2e (delta, phonemes), then one server per profile x talker with a
# load test (1..24 concurrent store dialogues: peak VRAM, dialogues answered, end-of-turn -> first-audio latency from
# the server's trace store, every thread's stack once per level to catch a stall), the number / date reading of each
# server, the hybrid-african e2e, and last the Omni CTC WER / CER of everything the servers said.
#
#   bash hybrid/lab/fresh_box.sh [OUT_DIR]        (default /workspace/runs; run it inside tmux; HF token in
#                                                  $HF_TOKEN or ~/.hf_token)
#
# Lab script: it downloads ~45 GB and keeps the GPU busy for about two hours.
set -o pipefail
cd "$(dirname "$0")/../.."
R=${1:-/workspace/runs}; mkdir -p "$R"
VENV=${VENV:-$PWD/.venv}; PY=$VENV/bin/python
L15=it,en,fr,de,es,pt,nl,ko,tr,ja,cs,hi,pl,ru,et; L14=it,en,fr,de,es,pt,nl,ko,tr,cs,hi,pl,ru,et; AF=sw,sn,lg,zu,xh,ha,ig,yo,rw,am
CS=${CS:-1,4,8,12,16,24}
step() { echo; echo "=== STEP $1 $(date +%T)"; }

lat() {  # first-audio spans (end of turn -> first agent audio) in a trace DB between two wall times
  "$PY" - "$1" "$2" "$3" <<'PY'
import sqlite3, sys
db, a, b = sys.argv[1], float(sys.argv[2]), float(sys.argv[3])
try:
    x = sorted(r[0] for r in sqlite3.connect(db).execute(
        "SELECT dur_ms FROM spans WHERE kind='first_audio' AND status IS NOT 'no_audio' AND dur_ms IS NOT NULL "
        "AND start_wall BETWEEN ? AND ?", (a, b)))
except Exception as e:
    print("LAT error", e); sys.exit()
q = lambda p: round(x[int(p * (len(x) - 1))]) if x else None
print("LAT_FIRST_AUDIO_MS n", len(x), "p50", q(.5), "p90", q(.9), "max", round(x[-1]) if x else None)
PY
}

wait_ready() { for _ in $(seq 1 240); do grep -q "^READY port=" "$1" && return 0; kill -0 "$2" 2>/dev/null || return 1; sleep 5; done; return 1; }

load() {  # url langs tag trace-db server-pid
  for c in ${CS//,/ }; do
    t0=$(date +%s.%N)
    ( sleep 20; kill -USR1 "$5" 2>/dev/null ) &      # one stack dump per level, 20 s in (serve.py faulthandler)
    "$PY" hybrid/lab/vram_load.py --url "$1" --langs "$2" --cs "$c" --out "$R/vram_$3_c$c.json" 2>&1 \
      | grep -aE "^VRAM|Traceback" | cut -c1-260
    t1=$(date +%s.%N); echo "LOAD $3 c=$c wall_s $("$PY" -c "print(round($t1-$t0,1))")"; lat "$4" "$t0" "$t1"
  done
}

serve_round() {  # profile(multi|african) tag TALKER-value-or-empty
  local port td log sp pg url
  [ "$1" = multi ] && port=8772 || port=8773
  url=ws://127.0.0.1:$port/v1/session; td=$R/tr_$2; log=$R/serve_$2.log
  if [ "$1" = multi ]; then
    setsid make hybrid-multi-serve HYBRID_PYTHON="$PY" HYBRID_LANGS=$L15 ${3:+TALKER=$3} HYBRID_TRACE_DIR="$td" \
      MULTI_ARGS="--max-sessions 24 --qwen-slots 24 --phoneme-batch-size 16" > "$log" 2>&1 & sp=$!
  else
    setsid make hybrid-african-serve HYBRID_PYTHON="$PY" ${3:+TALKER=$3} HYBRID_TRACE_DIR="$td" \
      AFRICAN_ARGS="--max-sessions 24 --qwen-slots 24 --phoneme-batch-size 16" > "$log" 2>&1 & sp=$!
  fi
  sleep 2; pg=$(ps -o pgid= $sp | tr -d " ")
  if wait_ready "$log" $sp; then
    local spid; spid=$(pgrep -g "$pg" -f "hybrid/server/serve.py" | head -1)
    grep -a "^READY" "$log" | grep -oE '"load_s": [0-9.]+' | head -1
    nvidia-smi --query-gpu=memory.used --format=csv,noheader | sed "s/^/VRAM_READY /"
    grep -E "VmHWM|VmRSS" /proc/"$spid"/status 2>/dev/null | tr -s " " | tr "\n" " " | sed "s/^/RAM_READY /"; echo
    curl -s -m 5 http://127.0.0.1:$port/health | sed "s/^/HEALTH /"
    if [ "$1" = african ]; then
      step "african-e2e-$2"; timeout 3600 make test-hybrid-african-e2e HYBRID_PYTHON="$PY" 2>&1 \
        | grep -aE "LANGS run|passed|failed|^FAILED|^E       AssertionError" | cut -c1-260
    fi
    step "load-$2"
    load "$url" "$([ "$1" = multi ] && echo $L15 || echo sw,zu,yo,ha,lg,rw,am)" "$2" "$td/f2_traces.sqlite" "$spid"
    grep -E "VmHWM|VmRSS" /proc/"$spid"/status 2>/dev/null | tr -s " " | tr "\n" " " | sed "s/^/RAM_AFTER_LOAD /"; echo
    step "numbers-say-$2"
    timeout 1800 "$PY" hybrid/lab/numbers_tts_bench.py say --out "$R/num" --url "$url" --tag "$2" \
      --langs "$([ "$1" = multi ] && echo $L15 || echo $AF)" 2>&1 | tail -3
  else
    echo "NOT_READY $2"; tail -25 "$log" | cut -c1-250
  fi
  kill -TERM -- -"$pg" 2>/dev/null; sleep 15; kill -0 $sp 2>/dev/null && kill -KILL -- -"$pg" 2>/dev/null
  grep -ac Traceback "$log" | sed "s/^/SERVER_TRACEBACKS /"
}

step install; t=$(date +%s)
bash scripts/install.sh all --phonemes --e2e --venv "$VENV" > "$R/install.log" 2>&1; rc=$?
grep -avE "Fetching|it/s\]|s/it\]" "$R/install.log" | tail -25
echo "INSTALL_S $(( $(date +%s) - t ))"
[ $rc = 0 ] || { echo "STEP_FAIL install rc=$rc"; echo "=== CHAIN_DONE"; exit 1; }
step test-engine; make test-engine HYBRID_PYTHON="$PY" 2>&1 | tail -2
step numbers-texts; "$PY" hybrid/lab/numbers_tts_bench.py texts --out "$R/num" --langs $L15,$AF 2>&1 | tail -2
for t in delta phon; do
  step "eu-e2e-$t"
  if [ $t = delta ]; then LG=$L15; EA="--qwen-slots 4"; else LG=$L14; EA="--qwen-slots 4 --talker-mode phonemes-eu --phoneme-batch-size 16"; fi
  HYBRID_E2E_OUT=$R/e2e_$t HYBRID_E2E_LANGS=$LG HYBRID_E2E_ARGS="$EA" HYBRID_LANGS=$L15 timeout 3600 \
    make test-hybrid-multi-e2e HYBRID_PYTHON="$PY" 2>&1 | grep -aE "^E2E|passed|failed|^E  " | cut -c1-260
done
serve_round multi eu_delta ""
serve_round multi eu_phon phonemes
serve_round african af_africatts ""
serve_round african af_phon phonemes
step numbers-asr
set -a; . "$HOME/mynah-s2s/hf/hybrid-african.env" 2>/dev/null; set +a
timeout 3600 "$PY" hybrid/lab/numbers_tts_bench.py asr --out "$R/num" --omni "${HYBRID_OMNI_1B_SAFETENSORS:-}" \
  --omni-tokens "${HYBRID_OMNI_TOKENS:-}" --omni-precision int4 --langs $L15,$AF 2>&1 | tail -40
echo; echo "=== CHAIN_DONE $(date +%T)"
