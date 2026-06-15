#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
VENDOR_DIR="$ROOT_DIR/vendor"
LLAMA_DIR="$VENDOR_DIR/llama.cpp"
PATCH_FILE="$ROOT_DIR/patches/matrix-diffusiongemma.patch"

mkdir -p "$VENDOR_DIR"

if ! command -v git >/dev/null 2>&1; then
  echo "git is required" >&2
  exit 1
fi

if ! command -v cmake >/dev/null 2>&1; then
  echo "cmake is required. Install it with: brew install cmake" >&2
  exit 1
fi

if [ ! -d "$LLAMA_DIR/.git" ]; then
  git clone https://github.com/ggml-org/llama.cpp "$LLAMA_DIR"
fi

cd "$LLAMA_DIR"
git fetch origin pull/24423/head:refs/heads/diffusiongemma-pr-24423
git checkout diffusiongemma-pr-24423

if git apply --reverse --check "$PATCH_FILE" >/dev/null 2>&1; then
  echo "MatrixGemma patch already applied"
else
  git apply --check "$PATCH_FILE"
  git apply "$PATCH_FILE"
fi

cmake -B build -DGGML_CUDA=OFF
cmake --build build -j --config Release --target llama-diffusion-cli

echo
echo "Built: $LLAMA_DIR/build/bin/llama-diffusion-cli"
