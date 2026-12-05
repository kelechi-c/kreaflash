# kreaflash

A faster Krea 2 (Raw and Turbo) inference runtime for Diffusers, using the same weights. Exact BF16 rewrites, plus selective FP8 on Hopper GPUs.

## Usage

```python
import torch
from diffusers import Krea2Pipeline
from kreaflash.pipeline import KreaFlashPipeline

pipe = Krea2Pipeline.from_pretrained("krea/Krea-2-Raw", torch_dtype=torch.bfloat16).to("cuda")
flash = KreaFlashPipeline.from_pipe(pipe)          # converts the stock pipeline in place
image, stats = flash("a prompt", seed=42, steps=28, guidance_scale=3.5)   # Turbo: steps=8, guidance_scale=0
```

`pip install git+https://github.com/kelechi-c/kreaflash`

`precision`: `"auto"` (FP8 on Hopper, BF16 elsewhere, the default) or `"bf16"`.

## Results

1024x1024, seed 42, warm.

### L40S

| configuration | Raw, 28 steps + CFG | Turbo, 8 steps | speedup (Raw / Turbo) |
| --- | ---: | ---: | ---: |
| Diffusers | 52.3 s | 7.57 s | 1x |
| kreaflash BF16 | 33.4 s | 4.80 s | 1.57x / 1.58x |

No native FP8 on L40S.

### H100

| configuration | Raw, 28 steps + CFG | Turbo, 8 steps | speedup (Raw / Turbo) |
| --- | ---: | ---: | ---: |
| Diffusers | 15.4 s | 2.31 s | 1x |
| kreaflash BF16 | 10.2 s | 1.50 s | 1.51x / 1.54x |
| kreaflash FP8 (auto) | 7.32 s | ~1.1 s* | 2.10x / ~2.0x |

\*Turbo FP8 is estimated from neighbouring variants, not timed warm.

BF16 is within stock's own numerical noise (33.7 dB PSNR vs stock); FP8 differs pixel-wise but looks the same at viewing size.

## How it works

L40S BF16 measurements:

### Text encoder, 76 -> 15 ms (5.1x)
- Remove the 474 middle padding tokens (exact under causal attention): 54 ms (1.4x)
- Stop at the last layer the DiT reads, and use native GQA: 50 ms (1.5x)
- `torch.compile` with 128-token buckets: 30 ms (2.5x)
- Cache the empty negative prompt: 15 ms (5.1x)

### DiT forward, 884 -> 582 ms (1.52x)
- Drop the 474 masked text-padding tokens, which also allows the fast unmasked attention kernel: 695 ms (1.27x)
- Text fusion and RoPE once per prompt, plus a regional compile of the repeated block: 614 ms (1.44x)
- Fusion-friendly RMSNorm/RoPE and an autotuned Triton GEMM for the narrow K/V projections: 582 ms (1.52x)

Runs at about 91% of the 212 TFLOPS the L40S sustains at its power limit.

### VAE decode, 230 -> 39 ms (5.9x)
- Collapse the single-frame causal 3D conv to an exact 2D conv: 136 ms (1.7x)
- `channels_last`: 108 ms (2.1x)
- `uint8` conversion on the GPU: 103 ms (2.2x)
- `torch.compile`: 39 ms (5.9x)

### FP8 on H100, end to end Raw 10.2 -> 7.32 s (1.40x over BF16, 2.10x over Diffusers)
- Rowwise-scaled FP8 GEMMs for the attention and MLP projections; the first step stays BF16 (and the last 4 Raw steps).
