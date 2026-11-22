#!/bin/bash
# The short GPU gate of a machine (about 5 minutes), before any long run: the environment is the pinned one, the
# server starts with its default limits, answers GET /health, holds one session, then 8 at once in 3 languages, and is
# still alive and healthy after them (peak VRAM, the server's RSS, the talker language cache).
#
#   make smoke [PROFILE=hybrid-multi|hybrid-african] [TALKER=phonemes] [HYBRID_PYTHON=...]
#
# Prints SMOKE_OK, or SMOKE_FAIL with the reason (exit 1).
set -o pipefail
cd "$(dirname "$0")/../.."
PROFILE=${PROFILE:-hybrid-multi}; PY=${HYBRID_PYTHON:-python3}; TALKER=${TALKER:-}
OUT=${SMOKE_OUT:-$(mktemp -d /tmp/smoke-XXXX)}; mkdir -p "$OUT"
fail() { echo "SMOKE_FAIL $*"; [ -n "${pg:-}" ] && kill -TERM -- -"$pg" 2>/dev/null; exit 1; }

EX=""; [ -n "$TALKER" ] && EX=phonemes; [ "$PROFILE" = hybrid-african ] && EX=african${TALKER:+,phonemes}
"$PY" scripts/check_env.py --extras "$EX" --cuda || fail "environment (scripts/check_env.py)"

if [ "$PROFILE" = hybrid-african ]; then port=8773; langs=sw,ha,zu; target=hybrid-african-serve; args=AFRICAN_ARGS
else port=8772; langs=it,en,fr; target=hybrid-multi-serve; args=MULTI_ARGS; fi
setsid make $target HYBRID_PYTHON="$PY" ${TALKER:+TALKER=$TALKER} HYBRID_TRACE_DIR="$OUT/tr" \
  $args="--max-sessions 8 --qwen-slots 8" > "$OUT/serve.log" 2>&1 &
sp=$!; sleep 2; pg=$(ps -o pgid= $sp | tr -d " ")
for _ in $(seq 1 120); do grep -q "^READY port=" "$OUT/serve.log" && break; kill -0 $sp 2>/dev/null || break; sleep 5; done
grep -q "^READY port=" "$OUT/serve.log" || { tail -15 "$OUT/serve.log"; fail "server not ready"; }
spid=$(ss -ltnp 2>/dev/null | grep "127.0.0.1:$port " | sed -nE 's/.*pid=([0-9]+).*/\1/p')
echo "READY $(grep -a '^READY' "$OUT/serve.log" | grep -oE '"load_s": [0-9.]+' | head -1)"
h=$(curl -s -m 5 -o "$OUT/h0.json" -w "%{http_code}" http://127.0.0.1:$port/health); echo "HEALTH $h $(cat "$OUT/h0.json")"
[ "$h" = 200 ] || fail "GET /health $h at start"
for c in 1 8; do
  "$PY" hybrid/lab/vram_load.py --url ws://127.0.0.1:$port/v1/session --langs $langs --cs $c --out "$OUT/load_$c.json" 2>&1 \
    | grep -a "^VRAM_LOAD" | cut -c1-160
  "$PY" -c "import json,sys; r=json.load(open('$OUT/load_$c.json'))['loads'][0]; sys.exit(r['answered'] != r['of'])" \
    || fail "$c sessions: not every dialogue answered"
  kill -0 "$spid" 2>/dev/null || fail "server died at $c sessions"
  echo "RSS $(grep -E 'VmRSS|VmHWM' /proc/$spid/status | tr -s ' ' | tr '\n' ' ')"
done
h=$(curl -s -m 5 -o "$OUT/h1.json" -w "%{http_code}" http://127.0.0.1:$port/health); echo "HEALTH $h $(cat "$OUT/h1.json")"
[ "$h" = 200 ] || fail "GET /health $h after the load"
grep -q "Traceback" "$OUT/serve.log" && fail "a traceback in the server log ($OUT/serve.log)"
kill -TERM -- -"$pg" 2>/dev/null; sleep 5; kill -KILL -- -"$pg" 2>/dev/null
echo "SMOKE_OK $PROFILE${TALKER:+ $TALKER} ($OUT)"
