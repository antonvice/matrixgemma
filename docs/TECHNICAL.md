# Technical Notes

MatrixGemma does not modify DiffusionGemma weights and does not use Transformers for the local 32 GB Mac path.

The project patches llama.cpp's DiffusionGemma entropy-bound denoiser. That sampler already has the pieces needed for a real Matrix effect:

- A 256-token random initialized canvas.
- Per-step logits for every canvas position.
- Entropy-based acceptance.
- Renoising of non-accepted positions.
- A live visual callback that prints intermediate canvases.

## What Changed

The patch in `patches/matrix-diffusiongemma.patch` changes five llama.cpp files:

- `common/common.h`: stores Matrix mode CLI parameters.
- `common/arg.cpp`: adds `--diffusion-matrix`, `--diffusion-matrix-fraction`, and `--diffusion-matrix-bias`.
- `examples/diffusion/diffusion.h`: passes Matrix settings into the entropy-bound sampler.
- `examples/diffusion/diffusion-cli.cpp`: connects CLI params to the sampler and disables device sampling when Matrix mode is active.
- `examples/diffusion/diffusion.cpp`: finds Matrix-looking token ids, initializes/renoises from them, and applies a decaying logit bias.

## Sampling Behavior

At startup, Matrix mode scans the tokenizer for tokens that decode entirely to:

- Hiragana
- Katakana
- Halfwidth Katakana
- Digits
- A small set of symbol characters

During entropy-bound denoising:

1. The initial canvas is sampled from those Matrix-looking token ids.
2. Non-accepted positions are renoised from the same token pool.
3. At each early denoising step, logits for Matrix token ids receive an additive bias.
4. The bias decays with a smoothstep schedule until normal model logits fully take over.

The result is not a post-processing animation. The model's actual denoising canvas is being conditioned.

## Tradeoffs

Matrix mode disables llama.cpp's device-side sampling shortcut because the patch needs editable host logits. This is slower, but it keeps the mechanism simple and real.

Stronger Matrix settings can leak kana into the final answer. Cleaner defaults:

```bash
MATRIX_BIAS=6 MATRIX_FRACTION=0.20 ./scripts/ask_matrix_gemma.sh "Explain entropy simply."
```

More dramatic defaults:

```bash
MATRIX_BIAS=14 MATRIX_FRACTION=0.40 ./scripts/ask_matrix_gemma.sh "Say hello from the simulation."
```

