#!/usr/bin/env bash
# One-command install on a Linux machine with an NVIDIA GPU: a venv, torch for the driver's CUDA, the engine's
# requirements, the models of the chosen profile, and the command to start it.
#
#   bash scripts/install.sh                         # hybrid-multi, 15 languages, delta talker
#   bash scripts/install.sh hybrid-multi --phonemes # + the phoneme talker (one model, 14 languages)
#   bash scripts/install.sh hybrid-african          # the ten African languages (AfricaTTS; --phonemes: + ours)
#   bash scripts/install.sh all --phonemes          # both profiles, both talkers
#
# Options: --venv DIR (default .venv), --langs it,en,... (hybrid-multi; default all 15), --e2e (also the recorded
# callers for the end-to-end tests), --no-models (environment only).
# The HF token (kyutai/pocket-tts is gated: accept its terms on the model page first) is read from $HF_TOKEN, else
# ~/.hf_token (the token alone, or a HF_TOKEN=... line), else the huggingface-cli login; it is never printed.
set -euo pipefail

TORCH=2.13.0                      # the torch the engine is validated with (pyproject.toml pins the same)
PROFILE="hybrid-multi"; PHON=""; VENV=".venv"; E2E=""; MODELS=1
LANGS="it,en,fr,de,es,pt,nl,ko,tr,ja,cs,hi,pl,ru,et"
while [ $# -gt 0 ]; do
  case "$1" in
    hybrid-multi|hybrid-african|all) PROFILE="$1" ;;
    --phonemes) PHON="TALKER=phonemes" ;;
    --venv) VENV="$2"; shift ;;
    --langs) LANGS="$2"; shift ;;
    --e2e) E2E="E2E_SAMPLES=1" ;;
    --no-models) MODELS=0 ;;
    -h|--help) sed -n 2,14p "$0"; exit 0 ;;
    *) echo "unknown option $1 (see --help)"; exit 2 ;;
  esac
  shift
done
cd "$(dirname "$0")/.."
. scripts/install_lib.sh
say() { printf '\n[install] %s\n' "$*"; }

# 1. the GPU and the driver's CUDA version -> the torch wheel index
command -v nvidia-smi >/dev/null || { echo "no nvidia-smi: an NVIDIA GPU and its driver are needed"; exit 1; }
GPU=$(nvidia-smi --query-gpu=name,memory.total --format=csv,noheader | head -1)
CUDA=$(cuda_version)
IDX=$(torch_index "$CUDA")
[ -n "$IDX" ] || { echo "driver CUDA ${CUDA} too old or not found: torch needs CUDA 12.4 or newer (update the NVIDIA driver)"; exit 1; }
say "GPU: $GPU, driver CUDA ${CUDA:0:2}.${CUDA:2}: torch from the $IDX index"
command -v python3 >/dev/null || { echo "python3 (3.12 or newer) is needed"; exit 1; }
python3 -c 'import sys; sys.exit(sys.version_info < (3, 12))' || { echo "python3 3.12 or newer is needed"; exit 1; }
command -v make >/dev/null || { echo "make is needed (apt install make)"; exit 1; }

# 2. the environment
if [ ! -x "$VENV/bin/python" ]; then
  say "venv $VENV"
  python3 -m venv "$VENV" || { echo "python3 -m venv failed (apt install python3-venv)"; exit 1; }
fi
PY="$(cd "$VENV" && pwd)/bin/python"
"$PY" -m pip install -q -U pip uv
"$PY" -c 'import torch; assert torch.cuda.is_available()' 2>/dev/null \
  || "$PY" -m uv pip install --python "$PY" "torch==$TORCH" --index-url "https://download.pytorch.org/whl/$IDX"
"$PY" -c "import torch, sys; sys.exit(torch.__version__.split('+')[0] != '$TORCH')" \
  || "$PY" -m uv pip install --python "$PY" --reinstall "torch==$TORCH" --index-url "https://download.pytorch.org/whl/$IDX"
"$PY" -m uv pip install --python "$PY" -r hybrid/requirements.txt
"$PY" -m uv pip install --python "$PY" pytest==9.1.1      # make test-engine (the pyproject's test extra)
"$PY" -c 'import torch; assert torch.cuda.is_available(), "torch does not see the GPU"; print("[install] torch", torch.__version__, "on", torch.cuda.get_device_name(0))'
"$PY" scripts/check_env.py --no-imports || { echo "the environment does not match the pinned versions (see above)"; exit 1; }
[ "$MODELS" = 1 ] || { say "environment ready ($PY); models not downloaded (--no-models)"; exit 0; }

# 3. the HF token, never printed
HF_TOKEN=$(read_hf_token "$HOME/.hf_token")
[ -n "${HF_TOKEN:-}" ] || { echo "no HF token: export HF_TOKEN=hf_... or put it in ~/.hf_token (a read token, with the terms of kyutai/pocket-tts accepted)"; exit 1; }
export HF_TOKEN
"$PY" -c 'from huggingface_hub import HfApi; HfApi().whoami()' >/dev/null 2>&1 || { echo "the HF token was refused (expired, or not a token?)"; exit 1; }
say "HF token accepted"

# 4. the models of the profile(s)
t0=$(date +%s)
if [ "$PROFILE" = hybrid-multi ] || [ "$PROFILE" = all ]; then
  say "hybrid-multi models ($LANGS${PHON:+, phoneme talker too})"
  make hybrid-multi-setup HYBRID_PYTHON="$PY" HYBRID_LANGS="$LANGS" $PHON $E2E
fi
if [ "$PROFILE" = hybrid-african ] || [ "$PROFILE" = all ]; then
  say "hybrid-african models${PHON:+ (phoneme talker too)}"
  make hybrid-african-setup HYBRID_PYTHON="$PY" $PHON $E2E
fi
EXTRAS=""; [ -n "$PHON" ] && EXTRAS=phonemes
{ [ "$PROFILE" = hybrid-african ] || [ "$PROFILE" = all ]; } && EXTRAS=african${PHON:+,phonemes}
"$PY" scripts/check_env.py --extras "$EXTRAS" --cuda || { echo "the installed environment is not the validated one (see above)"; exit 1; }
say "done in $(( $(date +%s) - t0 )) s. Start it (web UI on http://127.0.0.1:8787; on a remote box: ssh -L 8787:localhost:8787 ...):"
[ "$PROFILE" = hybrid-african ] || echo "  make hybrid-multi HYBRID_PYTHON=$PY HYBRID_LANGS=$LANGS $PHON"
[ "$PROFILE" = hybrid-multi ] || echo "  make hybrid-african HYBRID_PYTHON=$PY $PHON"
