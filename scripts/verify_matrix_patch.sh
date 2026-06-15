#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
BIN="$ROOT_DIR/vendor/llama.cpp/build/bin/llama-diffusion-cli"

if [ ! -x "$BIN" ]; then
  echo "missing llama-diffusion-cli. Run: ./scripts/bootstrap_macos_llamacpp.sh" >&2
  exit 1
fi

HELP="$("$BIN" --help 2>&1 || true)"

for flag in "--diffusion-matrix" "--diffusion-matrix-fraction" "--diffusion-matrix-bias"; do
  if ! grep -q -- "$flag" <<< "$HELP"; then
    echo "missing expected flag: $flag" >&2
    exit 1
  fi
done

echo "MatrixGemma patch verified: llama-diffusion-cli exposes Matrix diffusion flags."
