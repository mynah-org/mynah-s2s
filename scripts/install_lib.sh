# Functions of scripts/install.sh, kept apart so hybrid/tests/test_install.py can test them (no GPU needed).

# The driver's CUDA version as e.g. 134, from nvidia-smi: "CUDA Version: 13.0" (older drivers) or
# "CUDA UMD Version: 13.4" (newer ones), in the header or in -q; 0 when none is found.
cuda_version() {
  local v
  v=$( { nvidia-smi; nvidia-smi -q; } 2>/dev/null \
       | sed -n 's/.*CUDA \(UMD \)\{0,1\}Version *: *\([0-9][0-9]*\)\.\([0-9]*\).*/\2\3/p' | head -1)
  echo "${v:-0}"
}

# The PyTorch wheel index for a CUDA version (cu130 / cu128 / cu126 / cu124), or nothing when it is too old.
torch_index() {
  local c=$1
  if   [ "$c" -ge 130 ]; then echo cu130
  elif [ "$c" -ge 128 ]; then echo cu128
  elif [ "$c" -ge 126 ]; then echo cu126
  elif [ "$c" -ge 124 ]; then echo cu124
  fi
}

# The HF token: $HF_TOKEN, else the file given (the token alone or a HF_TOKEN=... line, spaces and quotes allowed),
# else the huggingface-cli login; nothing when there is none. Never printed by the installer.
read_hf_token() {
  local f=${1:-$HOME/.hf_token} t=${HF_TOKEN:-}
  if [ -z "$t" ] && [ -s "$f" ]; then
    t=$(sed -n "s/^[[:space:]]*\(export[[:space:]]*\)\{0,1\}\(HF_TOKEN[[:space:]]*=[[:space:]]*\)\{0,1\}[\"']\{0,1\}\(hf_[A-Za-z0-9]*\).*/\3/p" "$f" | head -1)
  fi
  if [ -z "$t" ] && [ -s "$HOME/.cache/huggingface/token" ]; then t=$(tr -d '[:space:]' < "$HOME/.cache/huggingface/token"); fi
  echo "$t"
}
