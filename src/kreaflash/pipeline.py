"""End-to-end Krea 2 generation from the three optimized modules, with the stock schedule and noise."""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from diffusers.pipelines.krea2.pipeline_krea2 import calculate_shift, retrieve_timesteps
from diffusers.utils.torch_utils import randn_tensor
from PIL import Image

from .dit import Block, FastDiT, FirstBlockCache, supports_rowwise_fp8
from .text_encoder import FastTextEncoder
from .vae import FastVAEDecoder


@dataclass(frozen=True)
class TierB:
    """Optional lossy savings for many-step CFG sampling. The default changes nothing.

    fb_threshold: first-block residual cache (0 disables).
    cfg_from / cfg_every: from step ``cfg_from``, run the unconditional branch only every ``cfg_every`` steps and
    reuse the last guidance direction (cond - uncond) in between.
    warmup / final: steps at the start and end that the first-block cache must compute in full.
    """

    fb_threshold: float = 0.0
    cfg_from: int | None = None
    cfg_every: int = 2
    warmup: int = 4
    final: int = 2


@dataclass(frozen=True)
class PrecisionPolicy:
    """FP8 family and step guards. stock_prefix uses the original masked BF16 blocks."""

    family: str = "bf16"
    bf16_first: int = 1
    bf16_last: int = 0
    stock_prefix: int = 0
    stock_conditioning: bool = False
    fast_accum: bool = True
    compact_prefix: bool = False
    preserve_rounding: bool = False

    def __post_init__(self) -> None:
        if self.family not in ("bf16", "mlp", "mlp+attn"):
            raise ValueError(f"unknown precision family {self.family!r}")
        if min(self.bf16_first, self.bf16_last, self.stock_prefix) < 0:
            raise ValueError("step guards must be nonnegative")
        if self.family != "bf16" and max(self.bf16_first, self.stock_prefix, self.bf16_last) == 0:
            raise ValueError("hybrid precision requires a BF16 guard")

    def uses_fp8(self, i: int, steps: int) -> bool:
        return self.family != "bf16" and max(self.stock_prefix, self.bf16_first) <= i < steps - self.bf16_last


class StockConditioning:
    """Prepare padded stock text once per branch, retaining shared BF16 blocks only for an exact prefix."""

    def __init__(self, pipe: Any, keep_blocks: bool, *, compact: bool = False, compile_blocks: bool = True) -> None:
        self.pipe = pipe
        self.blocks = tuple(pipe.transformer.transformer_blocks) if keep_blocks else ()
        self.compact = compact
        if keep_blocks and compact:
            # Repeated masked BF16 block with eager rounding and the same KV repetition as stock.
            self.blocks = tuple(Block(src).eval() for src in self.blocks)
            for block in self.blocks:
                block.gqa = False
                if compile_blocks:
                    block.compile(dynamic=False, options={"emulate_precision_casts": True})
        self.empty: tuple[torch.Tensor, torch.Tensor] | None = None

    def encode(self, prompt: str, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
        if not prompt and self.empty is not None:
            return self.empty
        embeds, mask = self.pipe.encode_prompt(prompt, device=device)
        model = self.pipe.transformer
        text = model.txt_in(model.text_fusion(embeds, attention_mask=mask[:, None, None, :]))
        if not prompt:
            self.empty = text, mask
        return text, mask

    def prefix_inputs(self, text: torch.Tensor, mask: torch.Tensor, real_length: int):
        if self.compact:
            length = min(mask.size(1), (real_length + 63) // 64 * 64)
            suffix = self.pipe.prompt_template_encode_num_suffix_tokens
            if length < mask.size(1):
                text = torch.cat((text[:, :length-suffix], text[:, -suffix:]), dim=1)
                mask = torch.cat((mask[:, :length-suffix], mask[:, -suffix:]), dim=1)
        return text, mask

    def predict(self, latents: torch.Tensor, timestep: torch.Tensor, text: torch.Tensor,
                rope: tuple[torch.Tensor, torch.Tensor], mask: torch.Tensor) -> torch.Tensor:
        model = self.pipe.transformer
        temb = model.time_embed(timestep, dtype=latents.dtype)
        mod = model.time_mod_proj(F.gelu(temb, approximate="tanh"))
        h = torch.cat((text, model.img_in(latents)), dim=1)
        for block in self.blocks:
            h = block(h, mod, rope, mask)
        return model.final_layer(h[:, text.size(1):], temb)


class KreaFlashPipeline:
    def __init__(self, pipe: Any, text: FastTextEncoder, dit: FastDiT, vae: FastVAEDecoder) -> None:
        """``pipe`` supplies the scheduler, latent packing and config of the stock Krea2Pipeline."""
        self.pipe, self.text, self.dit, self.vae = pipe, text, dit, vae
        self.device = vae.device
        self.policy = PrecisionPolicy()
        self.stock: StockConditioning | None = None

    @classmethod
    def from_pipe(cls, pipe: Any, *, text: FastTextEncoder | None = None, vae: FastVAEDecoder | None = None,
                  dit_mode: str | None = "default", vae_mode: str | None = "reduce-overhead",
                  text_mode: str | None = "reduce-overhead", fast_norm: bool = False,
                  sdpa_backend: str | None = None, kv_pack: bool = False,
                  use_cuda_graph: bool = False, precision: PrecisionPolicy | str = "auto",
                  dynamic_text: bool = False) -> KreaFlashPipeline:
        """Convert a loaded stock Krea2Pipeline in place (it can no longer be called afterwards).

        ``auto`` selects fast hybrid FP8 (``mlp+attn`` with sensitive-step BF16 guards) on native FP8 GPUs
        for maximum speed with strong perceptual quality, and v1 BF16 elsewhere.
        ``exact`` selects the pixel-locked stock-prefix hybrid policy (slower, passes strict pixel parity).
        ``bf16`` selects v1 explicitly. ``mlp`` and ``mlp+attn`` opt into those FP8 families directly.
        A PrecisionPolicy controls the exact step windows. Pass text and vae to share them between models.
        ``dynamic_text`` compiles the DiT block with a dynamic text length, for prompt sets with many lengths
        (static shapes recompile for every new length).
        """
        if isinstance(precision, str):
            turbo = pipe.config.is_distilled
            native_fp8 = supports_rowwise_fp8(pipe.transformer.img_in.weight)
            if precision == "auto":
                precision = (PrecisionPolicy(family="mlp+attn", bf16_first=1, bf16_last=0 if turbo else 4,
                                             fast_accum=True)
                             if native_fp8 else PrecisionPolicy())
            elif precision == "exact":
                precision = (PrecisionPolicy("mlp", stock_prefix=6 if turbo else 14, bf16_last=0 if turbo else 4,
                                             stock_conditioning=True)
                             if native_fp8 else PrecisionPolicy())
            else:
                precision = PrecisionPolicy(family=precision, bf16_last=0 if turbo else 4)
        stock = (StockConditioning(pipe, bool(precision.stock_prefix), compact=precision.compact_prefix,
                                   compile_blocks=dit_mode is not None)
                 if precision.stock_conditioning or precision.stock_prefix else None)
        if text is None:
            pipe.text_encoder.visual = None  # the vision tower is unused by text prompts
            text = FastTextEncoder(pipe, bucket=128, compile_mode=text_mode)
        if vae is None:
            vae = FastVAEDecoder(pipe.vae, compile_mode=vae_mode)
        dit = FastDiT(pipe.transformer)
        dit.fuse()
        if kv_pack:
            dit.pack_kv()
        else:
            dit.unpack()
        dit.set(gqa=True, upcast=True, fast_norm=fast_norm, sdpa_backend=sdpa_backend)
        native = dit.configure_fp8(precision.family, precision.fast_accum)
        dit.use_cuda_graph = use_cuda_graph
        dit.compile(dit_mode, preserve_rounding=precision.preserve_rounding,
                    dynamic=None if dynamic_text else False)
        # The stock VAE halves are not used again; only its config is.
        for module in (pipe.vae.encoder, pipe.vae.decoder):
            module.to("cpu")
        torch.cuda.empty_cache()
        flash = cls(pipe, text, dit, vae)
        flash.stock = stock
        flash.policy = precision if native or precision.family == "bf16" else PrecisionPolicy(
            stock_prefix=precision.stock_prefix, stock_conditioning=precision.stock_conditioning,
            compact_prefix=precision.compact_prefix, preserve_rounding=precision.preserve_rounding)
        return flash

    @torch.no_grad()
    def __call__(self, prompt: str, negative_prompt: str = "", *, seed: int = 42, steps: int = 28,
                 guidance_scale: float = 3.5, width: int = 1024, height: int = 1024,
                 tier_b: TierB = TierB()) -> tuple[Image.Image, dict[str, Any]]:
        pipe, device = self.pipe, self.device
        cfg = guidance_scale > 0

        def now() -> float:
            torch.cuda.synchronize() if device.type == "cuda" else None
            return time.perf_counter()

        start = now()
        grid_h, grid_w = (s // (pipe.vae_scale_factor * pipe.patch_size) for s in (height, width))
        prompts = [prompt, negative_prompt] if cfg else [prompt]
        branches, padded = [], []
        if self.stock is not None:
            features = [self.stock.encode(p, device) for p in prompts]
            encoded = now()
            for full, mask in features:
                short = full[mask].unsqueeze(0).contiguous()
                branches.append((short, self.dit.prepare_rope(short.size(1), grid_h, grid_w, device)))
                if self.policy.stock_prefix:
                    full, mask = self.stock.prefix_inputs(full, mask, short.size(1))
                    full_mask = F.pad(mask, (0, grid_h * grid_w), value=True)[:, None, None, :]
                    padded.append((full, self.dit.prepare_rope(full.size(1), grid_h, grid_w, device), full_mask))
        else:
            embeds = [self.text.encode(p) for p in prompts]
            encoded = now()
            for features in embeds:
                text = self.dit.prepare_text(features)
                branches.append((text, self.dit.prepare_rope(text.shape[1], grid_h, grid_w, device)))

        # Noise, schedule and update arithmetic exactly as Krea2Pipeline.__call__.
        latent_h, latent_w = height // pipe.vae_scale_factor, width // pipe.vae_scale_factor
        channels = self.dit.model.config.in_channels // pipe.patch_size**2
        generator = torch.Generator(device).manual_seed(seed)
        noise = randn_tensor((1, channels, latent_h, latent_w), generator=generator, device=device,
                             dtype=branches[0][0].dtype)
        latents = pipe._pack_latents(noise, 1, channels, latent_h, latent_w)
        scheduler = pipe.scheduler
        sigmas = np.linspace(1.0, 1 / steps, steps)
        mu = 1.15 if pipe.config.is_distilled else calculate_shift(
            latents.shape[1], scheduler.config.get("base_image_seq_len", 256),
            scheduler.config.get("max_image_seq_len", 6400), scheduler.config.get("base_shift", 0.5),
            scheduler.config.get("max_shift", 1.15))
        timesteps, _ = retrieve_timesteps(scheduler, steps, device, sigmas=sigmas, mu=mu)
        scheduler.set_begin_index(0)

        caches = [FirstBlockCache(tier_b.fb_threshold) if tier_b.fb_threshold > 0 else None for _ in branches]
        forwards, direction = 0, None
        ready = now()
        for i, t in enumerate(timesteps):
            timestep = (t / scheduler.config.num_train_timesteps).expand(1).to(latents.dtype)
            for cache in caches:
                if cache is not None:
                    cache.force = i < tier_b.warmup or i >= len(timesteps) - tier_b.final

            def predict(branch: int) -> torch.Tensor:
                if i < self.policy.stock_prefix:
                    return self.stock.predict(latents, timestep, *padded[branch])
                text, rope = branches[branch]
                if self.policy.uses_fp8(i, len(timesteps)):
                    return self.dit(latents, text, timestep, rope, caches[branch], use_fp8=True)
                return self.dit(latents, text, timestep, rope, caches[branch])

            velocity = predict(0)
            forwards += 1
            if cfg:
                offset = None if tier_b.cfg_from is None else i - tier_b.cfg_from
                if direction is None or offset is None or offset < 0 or offset % tier_b.cfg_every == 0:
                    direction = velocity - predict(1)
                    forwards += 1
                velocity = velocity + guidance_scale * direction
            latents = scheduler.step(velocity, t, latents, return_dict=False)[0]
        denoised = now()

        z = self.vae.denormalize(pipe._unpack_latents(latents, height, width))
        pixels = self.vae.decode_uint8(z)
        image = Image.fromarray(pixels[0].cpu().numpy())
        end = now()
        skipped = sum(c.skipped for c in caches if c is not None)
        return image, {
            "total_ms": (end - start) * 1e3, "text_ms": (encoded - start) * 1e3,
            "prepare_ms": (ready - encoded) * 1e3, "denoise_ms": (denoised - ready) * 1e3,
            "vae_ms": (end - denoised) * 1e3, "dit_forwards": forwards, "dit_forwards_cached": skipped,
            "text_tokens": [b[0].shape[1] for b in branches],
            "precision": self.policy.family, "stock_prefix_steps": min(steps, self.policy.stock_prefix),
            "fp8_steps": sum(self.policy.uses_fp8(i, len(timesteps)) for i in range(len(timesteps))),
        }
