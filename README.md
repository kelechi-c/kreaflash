# kreaflash

Faster inference for [Krea 2](https://huggingface.co/krea) (Raw and Turbo) in Diffusers, using the same weights. On an H100, Raw at 1024² goes from 15.4 s with stock Diffusers to 7.3 s, and from 52.3 s on an L40S. BF16 alone gives about 1.5×, and selective FP8 brings it to 2.1×.

```python
import torch
from diffusers import Krea2Pipeline
from kreaflash.pipeline import KreaFlashPipeline

pipe = Krea2Pipeline.from_pretrained("krea/Krea-2-Raw", torch_dtype=torch.bfloat16).to("cuda")
flash = KreaFlashPipeline.from_pipe(pipe)          # converts the stock pipeline in place
image, stats = flash("a prompt", seed=42, steps=28, guidance_scale=3.5)   # Turbo: steps=8, guidance_scale=0
```

`precision`:
- `"auto"`, the default, uses hybrid FP8 on GPUs with native FP8 (Hopper) and BF16 everywhere else.
- `"exact"` is the FP8 policy that matches stock pixel for pixel.
- `"bf16"` turns FP8 off.

## Results

1024 × 1024, seed 42, warm, no quantized weights.

| configuration | Raw, 28 steps + CFG | Turbo, 8 steps | Raw vs same-GPU stock | strict image check (Raw / Turbo, 5 prompts) |
| --- | ---: | ---: | ---: | --- |
| L40S, stock Diffusers | 52.3 s | 7.57 s | 1× | reference |
| L40S, `bf16` | 33.4 s | 4.80 s | 1.57× | passed on its one prompt |
| H100, stock Diffusers | 15.4 s | 2.31 s | 1× | reference |
| H100, `bf16` | 10.2 s | 1.50 s | 1.51× | 3/5, 1/5 |
| H100, `exact` | 11.9 s | 1.95 s | 1.29× | **5/5, 5/5** |
| H100, `auto` (default) | **7.32 s** | about 1.1 s* | **2.10×** | 0/5, 0/5 |

\*Auto Turbo was never timed warm; the range 1.09–1.16 s comes from two neighbouring variants.

The strict check compares against stock's own noise floor: stock run with 64-token text padding instead of 512. BF16 Raw on the L40S reached 33.7 dB PSNR / 0.976 SSIM against the stock render, closer than stock's own floor of 32.8 dB / 0.972. `auto` fails the strict check but looks the same at viewing size.

## What it does

Each change below is exact in BF16 unless marked otherwise.

- **Text encoder (76 → 15 ms):**
  - Removes the 474 tokens of middle padding. Causal attention plus real-token positions leave the outputs unchanged.
  - Stops at the last layer the DiT reads, and drops the vision tower.
  - Uses native grouped-query attention.
  - Pads to 128-token buckets so the compiled graph sees a fixed shape.
  - Caches the empty negative prompt.
- **DiT (884 → 582 ms per forward on the L40S):**
  - Drops the masked text padding: the DiT attended to 512 text tokens, 474 of them padding. With no mask, attention also gets the fast kernel.
  - Computes text fusion and RoPE once per prompt, not once per step.
  - Rewrites norms and RoPE so the compiler can fuse them.
  - Compiles the repeated block regionally (one graph for all 28 blocks).
  - Runs at about 91% of what the L40S sustains at its power limit (212 TFLOPS sustained, against 362 on the spec sheet).
- **VAE (230 → 39 ms):**
  - Collapses the single-frame causal 3D convolution to an exact 2D one.
  - Uses the channels_last memory layout.
  - Converts to uint8 on the GPU before copying back.
  - Compiles the decoder.
- **FP8 (H100, v2):**
  - Runs the attention and MLP projections as rowwise-scaled FP8 matrix multiplies.
  - Keeps the first step in BF16, and the last 4 Raw steps too.
  - `exact` instead runs the first 14 Raw steps (6 for Turbo) on the stock masked BF16 path, then FP8 MLPs.
- **Tier B (lossy, off by default):** a first-block cache and reuse of the CFG direction. Neither is validated across prompts.

## Notes

- **Many different prompt lengths:**
  - With text padding gone, each new text length is a new shape for the compiled DiT, so a static compile recompiles for every length.
  - For dataset generation, pass `dynamic_text=True`. The block then compiles with a dynamic text length after the second length it sees.
  - Alternatively, pass `dit_mode=None` to run eagerly.
- **Batch size:** `__call__` renders one image at a time. For batches, use the stock pipeline.
- **Versions:** torch 2.9–2.15, diffusers 0.43.0, transformers 5.24.1.
- **Install:** `pip install git+https://github.com/kelechi-c/kreaflash`
