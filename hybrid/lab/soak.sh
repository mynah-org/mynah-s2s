#!/bin/bash
# The soak matrix, one server at a time (`make soak`, opt-in, GPU): for each talker configuration a fresh server
# (hybrid-multi, or hybrid-african for the africa-* configs), then hybrid/lab/soak.py over its cases; a summary table
# at the end.
#
#   make soak [CONFIGS="delta-cap3 delta-cap6 delta-cap15 phonemes africa-tts africa-phonemes"] [CASES=4x3,8x3,16x3,24x3,8x4,16x4,8x8,16x15]
#             [ROUNDS=3] [HYBRID_PYTHON=...]          (quick: ROUNDS=1 CASES=8x3,16x15)
set -o pipefail
cd "$(dirname "$0")/../.."
PY=${HYBRID_PYTHON:-python3}; OUT=${SOAK_OUT:-$(mktemp -d /tmp/soak-XXXX)}; mkdir -p "$OUT"
CONFIGS=${CONFIGS:-"delta-cap3 delta-cap6 delta-cap15 phonemes"}
CASES=${CASES:-4x3,8x3,16x3,24x3,8x4,16x4,8x8,16x15}; ROUNDS=${ROUNDS:-3}
L15=it,en,fr,de,es,pt,nl,ko,tr,ja,cs,hi,pl,ru,et; L14=it,en,fr,de,es,pt,nl,ko,tr,cs,hi,pl,ru,et
A10=sw,sn,lg,zu,xh,ha,ig,yo,rw,am; A7=sw,lg,zu,ha,yo,rw,am          # A7: the languages the African phoneme model serves
for cfg in $CONFIGS; do
  PORT=8772; TARGET=hybrid-multi-serve; ARGS=MULTI_ARGS
  case $cfg in
    delta-cap*) n=${cfg#delta-cap}; T=""; LG=$L15
                EXTRA="--talker-vram-langs $n --talker-vram-cap hard --pocket-preload $(echo $L15 | cut -d, -f1-$n)";;
    phonemes)   T=phonemes; LG=$L14; EXTRA="--phoneme-batch-size 16";;
    africa-tts|africa-phonemes)
                PORT=8773; TARGET=hybrid-african-serve; ARGS=AFRICAN_ARGS; EXTRA=""
                if [ $cfg = africa-tts ]; then T=africatts; LG=$A10; else T=phonemes; LG=$A7; EXTRA="--phoneme-batch-size 16"; fi;;
    *) echo "unknown config $cfg"; continue;;
  esac
  while [ "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader | wc -l)" != 0 ]; do
    echo "waiting for a free GPU before $cfg"; sleep 10; done
  setsid make $TARGET HYBRID_PYTHON="$PY" HYBRID_LANGS=$L15 ${T:+TALKER=$T} HYBRID_TRACE_DIR="$OUT/tr_$cfg" \
    $ARGS="--max-sessions 24 --qwen-slots 24 $EXTRA" > "$OUT/serve_$cfg.log" 2>&1 &
  sp=$!; sleep 2; pg=$(ps -o pgid= $sp | tr -d " ")
  for _ in $(seq 1 120); do grep -q "^READY port=" "$OUT/serve_$cfg.log" && break; kill -0 $sp 2>/dev/null || break; sleep 5; done
  if grep -q "^READY port=" "$OUT/serve_$cfg.log"; then
    spid=$(ss -ltnp 2>/dev/null | grep "127.0.0.1:$PORT " | sed -nE 's/.*pid=([0-9]+).*/\1/p')
    echo "=== $cfg READY $(grep -a '^READY' "$OUT/serve_$cfg.log" | grep -oE '"load_s": [0-9.]+' | head -1)"
    "$PY" hybrid/lab/soak.py --url ws://127.0.0.1:$PORT/v1/session --trace-db "$OUT/tr_$cfg/f2_traces.sqlite" \
      --langs $LG --cases "$CASES" --rounds "$ROUNDS" --pid "$spid" --tag "$cfg" --out "$OUT/soak_$cfg.json" 2>&1 \
      | grep -aE "^SOAK"
  else
    echo "=== $cfg NOT_READY"; tail -15 "$OUT/serve_$cfg.log"
  fi
  grep -c Traceback "$OUT/serve_$cfg.log" | sed "s/^/SERVER_TRACEBACKS $cfg /"
  grep -q "Segmentation fault" "$OUT/serve_$cfg.log" && echo "SEGFAULT $cfg"
  kill -TERM -- -"$pg" 2>/dev/null; sleep 10; kill -KILL -- -"$pg" 2>/dev/null
done
"$PY" - "$OUT" <<'PY'
import glob, json, sys
print("\nconfig        case    answered  first audio p50/p95/max   asr p50/p95  llm p50/p95  tts p50/p95  underr cancel  gpu MiB  rss MiB  loads evict qwait")
for f in sorted(glob.glob(sys.argv[1] + "/soak_*.json")):
    d = json.load(open(f))
    for r in d["cases"]:
        g = lambda k: f"{r.get(k + '_p50_ms')!s}/{r.get(k + '_p95_ms')!s}"
        print(f"{d['tag']:<13} {r['c']:>2}x{r['k']:<3} r{r['round']}  {r['answered']:>2}/{r['of']:<3}  "
              f"{r['p50_ms']!s:>5}/{r['p95_ms']!s:>5}/{r['max_ms']!s:>6}   {g('asr'):>11}  {g('llm'):>11}  {g('tts'):>11}  {r.get('underruns_per_session')!s:>6} {r.get('cancels')!s:>6}  "
              f"{r['gpu_mib']!s:>7}  {r['rss_mib']!s:>7}  {r['loads']!s:>5} {r['evictions']!s:>5} {r['queue_wait_ms_max']!s}")
PY
echo "SOAK_DONE $OUT"
