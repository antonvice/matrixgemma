#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
MODEL_DIR="$ROOT_DIR/models/diffusiongemma-26B-A4B-it-GGUF"

if ! command -v hf >/dev/null 2>&1; then
  echo "Installing Hugging Face CLI into the current Python environment..."
  python3 -m pip install -U "huggingface_hub[cli]"
fi

mkdir -p "$MODEL_DIR"

hf download unsloth/diffusiongemma-26B-A4B-it-GGUF \
  --local-dir "$MODEL_DIR" \
  --include "*Q4_K_M*"

echo
echo "Downloaded Q4_K_M files to: $MODEL_DIR"
