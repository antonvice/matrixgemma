#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
BIN="$ROOT_DIR/vendor/llama.cpp/build/bin/llama-diffusion-cli"
MODEL="${DIFFUSIONGEMMA_MODEL:-$ROOT_DIR/models/diffusiongemma-26B-A4B-it-GGUF/diffusiongemma-26B-A4B-it-Q4_K_M.gguf}"

if [ $# -eq 0 ]; then
  echo "usage: $0 'your question here'" >&2
  exit 1
fi

if [ ! -x "$BIN" ]; then
  echo "missing llama-diffusion-cli. Run: ./scripts/bootstrap_macos_llamacpp.sh" >&2
  exit 1
fi

if [ ! -f "$MODEL" ]; then
  echo "missing model: $MODEL" >&2
  echo "Run: ./scripts/download_diffusiongemma_q4.sh" >&2
  exit 1
fi

PROMPT="$*"

exec "$BIN" \
  -m "$MODEL" \
  -ngl "${N_GPU_LAYERS:-99}" \
  -n "${N_PREDICT:-256}" \
  -p "$PROMPT" \
  -cnv \
  --diffusion-eb auto \
  --diffusion-eb-max-steps "${MATRIX_STEPS:-48}" \
  --diffusion-blocks "${MATRIX_BLOCKS:-1}" \
  --diffusion-visual \
  --diffusion-visual-interval "${MATRIX_VISUAL_INTERVAL:-1}" \
  --diffusion-matrix \
  --diffusion-matrix-fraction "${MATRIX_FRACTION:-0.30}" \
  --diffusion-matrix-bias "${MATRIX_BIAS:-10.0}"
