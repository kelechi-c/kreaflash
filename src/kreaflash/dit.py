"""Krea 2 transformer with BF16 and selective rowwise FP8 projections: the weights and math of Krea2Transformer2DModel, less overhead.

Exact-math changes: no text padding (so no attention mask), text fusion and RoPE computed once per prompt,
native grouped-query attention, Inductor-fusible inline FP32 RMSNorm + AdaLN + RoPE, optional cuDNN SDPA,
and a compiled repeated block (with optional zero-clone whole-forward CUDA graph). Normalisation, RoPE and
modulation keep the stock FP32 precision. Packing QKV+gate and gate+up into single GEMMs is available for
ablation only: full packing measured slower on the L40S.
"""

from __future__ import annotations

from contextlib import nullcontext
from dataclasses import dataclass, field

import torch
import torch.nn.functional as F
from torch import Tensor, nn
from torch.nn.attention import SDPBackend, sdpa_kernel

type Rope = tuple[Tensor, Tensor]

_SDPA_BACKENDS: dict[str, list[SDPBackend]] = {
    "cudnn": [SDPBackend.CUDNN_ATTENTION],
    "flash": [SDPBackend.FLASH_ATTENTION],
    "mem_efficient": [SDPBackend.EFFICIENT_ATTENTION],
}


def rms(x: Tensor, scale: Tensor, eps: float, upcast: bool) -> Tensor:
    if upcast:  # the stock form: explicit FP32 copy in and out
        return F.rms_norm(x.float(), x.shape[-1:], scale, eps).to(x.dtype)
    return F.rms_norm(x, x.shape[-1:], scale, eps)  # same FP32 accumulation, no materialised casts


def rms_fp32(x: Tensor, scale: Tensor, eps: float) -> Tensor:
    """Inline FP32 RMSNorm that Inductor fuses with adjacent AdaLN, residual add, or RoPE."""
    xf = x.float()
    return xf * torch.rsqrt(xf.square().mean(dim=-1, keepdim=True) + eps) * scale


def rotate(x: Tensor, rope: Rope) -> Tensor:
    """diffusers apply_rotary_emb(sequence_dim=1) for (B, L, heads, D)."""
    cos, sin = rope[0][None, :, None, :], rope[1][None, :, None, :]
    real, imag = x.reshape(*x.shape[:-1], -1, 2).unbind(-1)
    rotated = torch.stack([-imag, real], dim=-1).flatten(-2)
    return (x.float() * cos + rotated.float() * sin).to(x.dtype)


def rotate_fp32(xf: Tensor, rope: Rope) -> Tensor:
    """Half-table FP32 RoPE for Inductor fusion straight out of rms_fp32 (no BF16 round-trip)."""
    cos, sin = rope[0][None, :, None, 0::2], rope[1][None, :, None, 0::2]
    pair = xf.unflatten(-1, (-1, 2))
    x0, x1 = pair[..., 0], pair[..., 1]
    return torch.stack((x0 * cos - x1 * sin, x1 * cos + x0 * sin), dim=-1).flatten(-2)


def _param(value: Tensor) -> nn.Parameter:
    return nn.Parameter(value.detach(), requires_grad=False)


def supports_rowwise_fp8(weight: Tensor) -> bool:
    return (weight.is_cuda and weight.dtype == torch.bfloat16 and torch.version.cuda is not None
            and hasattr(torch, "_scaled_mm") and torch.cuda.get_device_capability(weight.device)[0] >= 9)


def quantize_rows(x: Tensor) -> tuple[Tensor, Tensor]:
    scale = (x.abs().amax(dim=1, keepdim=True).float() / 448.0).clamp_min(1e-12)
    return (x.float() / scale).to(torch.float8_e4m3fn), scale


class FP8Projections(nn.Module):
    """Pack selected weight rows once. BF16 originals serve the guarded timesteps."""

    def __init__(self, block: nn.Module, family: str, fast_accum: bool) -> None:
        super().__init__()
        self.attention = family == "mlp+attn"
        self.fast_accum = fast_accum
        names = ("gate", "up", "down") + (("q", "k", "v", "g", "out") if self.attention else ())
        for name in names:
            weight, scale = quantize_rows(getattr(block, name).detach())
            self.register_buffer(name, weight.contiguous(), persistent=False)
            self.register_buffer(name + "_scale", scale.t().contiguous(), persistent=False)

    def forward(self, x: Tensor, names: tuple[str, ...]) -> list[Tensor]:
        rows, scales = quantize_rows(x.reshape(-1, x.shape[-1]).contiguous())
        outputs = []
        for name in names:
            result = torch._scaled_mm(rows, getattr(self, name).t(), scale_a=scales,
                                      scale_b=getattr(self, name + "_scale"), out_dtype=torch.bfloat16,
                                      use_fast_accum=self.fast_accum)
            outputs.append(result.view(*x.shape[:-1], -1))
        return outputs


class Block(nn.Module):
    """Krea2TransformerBlock over the same weight tensors, with switchable levers for ablation."""

    def __init__(self, src: nn.Module) -> None:
        super().__init__()
        attn, ff = src.attn, src.ff
        self.heads, self.kv_heads, self.eps = attn.num_heads, attn.num_kv_heads, src.norm1.eps
        self.width, self.kv_width = attn.hidden_size, attn.num_kv_heads * attn.head_dim
        self.table = _param(src.scale_shift_table)
        table_one = src.scale_shift_table.detach().clone()
        table_one[..., 0, :] += 1.0
        table_one[..., 3, :] += 1.0
        self.register_buffer("table_one", table_one)
        self.q, self.k, self.v = (_param(m.weight) for m in (attn.to_q, attn.to_k, attn.to_v))
        self.g, self.out = _param(attn.to_gate.weight), _param(attn.to_out[0].weight)
        self.gate, self.up, self.down = (_param(m.weight) for m in (ff.gate, ff.up, ff.down))
        for name, norm in (("n1", src.norm1), ("n2", src.norm2), ("nq", attn.norm_q), ("nk", attn.norm_k)):
            # Stock forms `1 + weight` in FP32 on every call.
            self.register_buffer(name, norm.weight.detach().float() + 1.0)
        self.packed = False
        self.kv_packed = False
        self.gqa = True
        self.upcast = True  # stock precision; compiling removes the materialised copies
        self.fast_norm = False  # inline FP32 rms_fp32 + fused AdaLN + fused QK-norm/RoPE
        self.sdpa_backend: str | None = None
        self.fp8: FP8Projections | None = None
        self.transposed = False

    def linear(self, x: Tensor, weight: Tensor) -> Tensor:
        return x @ weight if self.transposed else F.linear(x, weight)

    @torch.no_grad()
    def transpose_weights(self) -> None:
        """Toggle between nn.Linear layout (out, in) and contiguous (in, out), which selects other GEMM kernels."""
        for name, weight in list(self._parameters.items()):
            if name != "table":
                setattr(self, name, _param(weight.t().contiguous()))
        self.transposed = not self.transposed

    @torch.no_grad()
    def pack(self) -> None:
        """Concatenate weights that multiply the same input, freeing the originals."""
        if self.packed:
            return
        if self.kv_packed:
            self.unpack()
        if self.transposed:
            raise ValueError("pack before transposing")
        self.qkvg = _param(torch.cat([self.q, self.k, self.v, self.g]))
        del self.q, self.k, self.v, self.g
        self.gate_up = _param(torch.cat([self.gate, self.up]))
        del self.gate, self.up
        self.packed = True

    @torch.no_grad()
    def pack_kv(self) -> None:
        """Pack only the smaller K and V projections (3072 x 6144), leaving large GEMMs unpacked."""
        if self.kv_packed:
            return
        if self.packed:
            self.unpack()
        if self.transposed:
            raise ValueError("pack_kv before transposing")
        self.kv = _param(torch.cat([self.k, self.v]))
        del self.k, self.v
        self.kv_packed = True

    @torch.no_grad()
    def unpack(self) -> None:
        """Undo ``pack`` or ``pack_kv`` (for ablations): full packing measured slower on the L40S."""
        if self.packed:
            sizes = [self.width, self.kv_width, self.kv_width, self.width]
            for name, part in zip("qkvg", self.qkvg.split(sizes)):
                setattr(self, name, _param(part.clone()))
            self.gate, self.up = (_param(part.clone()) for part in self.gate_up.chunk(2))
            del self.qkvg, self.gate_up
            self.packed = False
        if self.kv_packed:
            self.k, self.v = (_param(part.clone()) for part in self.kv.chunk(2))
            del self.kv
            self.kv_packed = False

    def forward(self, x: Tensor, temb: Tensor, rope: Rope, attention_mask: Tensor | None = None,
                use_fp8: bool = False) -> Tensor:
        dtype = x.dtype
        if self.fast_norm:
            modulation = temb.unflatten(-1, (6, -1)) + self.table_one
            pre_scale, pre_shift, pre_gate, post_scale, post_shift, post_gate = modulation.unbind(-2)
            h = (rms_fp32(x, self.n1, self.eps) * pre_scale + pre_shift).to(dtype)
        else:
            modulation = temb.unflatten(-1, (6, -1)) + self.table
            pre_scale, pre_shift, pre_gate, post_scale, post_shift, post_gate = modulation.unbind(-2)
            h = (1.0 + pre_scale) * rms(x, self.n1, self.eps, self.upcast) + pre_shift

        fp8 = self.fp8 if use_fp8 else None
        if fp8 is not None and fp8.attention:
            q, k, v, g = fp8(h, ("q", "k", "v", "g"))
        elif self.packed:
            q, k, v, g = self.linear(h, self.qkvg).split([self.width, self.kv_width, self.kv_width, self.width], -1)
        elif self.kv_packed:
            q, g = self.linear(h, self.q), self.linear(h, self.g)
            k, v = self.linear(h, self.kv).chunk(2, dim=-1)
        else:
            q, k, v, g = (self.linear(h, w) for w in (self.q, self.k, self.v, self.g))

        if self.fast_norm:
            q = rotate_fp32(rms_fp32(q.unflatten(-1, (self.heads, -1)), self.nq, self.eps), rope).to(dtype).transpose(1, 2)
            k = rotate_fp32(rms_fp32(k.unflatten(-1, (self.kv_heads, -1)), self.nk, self.eps), rope).to(dtype).transpose(1, 2)
        else:
            q = rms(q.unflatten(-1, (self.heads, -1)), self.nq, self.eps, self.upcast)
            k = rms(k.unflatten(-1, (self.kv_heads, -1)), self.nk, self.eps, self.upcast)
            q, k = rotate(q, rope).transpose(1, 2), rotate(k, rope).transpose(1, 2)
        v = v.unflatten(-1, (self.kv_heads, -1)).transpose(1, 2)
        if not self.gqa:
            groups = self.heads // self.kv_heads
            k, v = k.repeat_interleave(groups, dim=1), v.repeat_interleave(groups, dim=1)
        ctx = sdpa_kernel(_SDPA_BACKENDS[self.sdpa_backend]) if self.sdpa_backend else nullcontext()
        with ctx:
            attn = F.scaled_dot_product_attention(q, k, v, attn_mask=attention_mask, enable_gqa=self.gqa)
        attn = attn.transpose(1, 2).flatten(2) * torch.sigmoid(g)
        out = fp8(attn, ("out",))[0] if fp8 is not None and fp8.attention else self.linear(attn, self.out)
        x = x + pre_gate * out

        if self.fast_norm:
            h = (rms_fp32(x, self.n2, self.eps) * post_scale + post_shift).to(dtype)
        else:
            h = (1.0 + post_scale) * rms(x, self.n2, self.eps, self.upcast) + post_shift
        if fp8 is not None:
            g, u = fp8(h, ("gate", "up"))
            return x + post_gate * fp8(F.silu(g) * u, ("down",))[0]
        if self.packed:
            g, u = self.linear(h, self.gate_up).chunk(2, dim=-1)
        else:
            g, u = self.linear(h, self.gate), self.linear(h, self.up)
        return x + post_gate * self.linear(F.silu(g) * u, self.down)


@dataclass
class FirstBlockCache:
    """Tier B (lossy): reuse the residual of blocks 1..N while block 0's residual barely changes.

    One instance per CFG branch. ``threshold`` bounds the accumulated relative L1 change since the last full forward.
    """

    threshold: float
    previous: Tensor | None = field(default=None, repr=False)
    rest: Tensor | None = field(default=None, repr=False)
    accumulated: float = 0.0
    skipped: int = 0
    force: bool = False  # set on steps that must be computed in full

    def reusable(self, first: Tensor) -> bool:
        previous, self.previous = self.previous, first
        if previous is None or self.rest is None:
            return False
        self.accumulated += ((first - previous).float().abs().mean() / previous.float().abs().mean()).item()
        if not self.force and self.accumulated < self.threshold:
            self.skipped += 1
            return True
        self.accumulated = 0.0
        return False


class FastDiT:
    """Drives a loaded Krea2Transformer2DModel. ``fuse()`` rewrites its blocks in place (weights are shared)."""

    def __init__(self, transformer: nn.Module) -> None:
        self.model = transformer
        self.clone_blocks = False  # CUDA graphs overwrite their output buffers on the next replay
        self.use_cuda_graph = False
        self._graphs: dict[tuple[int, int, int, bool], tuple[torch.cuda.CUDAGraph, Tensor, Tensor, Tensor, Rope, Tensor]] = {}

    @property
    def blocks(self) -> nn.ModuleList:
        return self.model.transformer_blocks

    def fuse(self) -> None:
        for i, block in enumerate(self.blocks):
            if not isinstance(block, Block):
                self.blocks[i] = Block(block).eval()

    def configure_fp8(self, family: str, fast_accum: bool = True) -> bool:
        """Return whether native rowwise FP8 is active for this model."""
        if family not in ("bf16", "mlp", "mlp+attn"):
            raise ValueError(f"unknown precision {family!r}")
        weight = self.blocks[0].table
        enabled = family != "bf16" and supports_rowwise_fp8(weight)
        self.clear_graphs()
        for block in self.blocks:
            if enabled and (block.packed or block.transposed or (block.kv_packed and family == "mlp+attn")):
                raise ValueError("FP8 requires unpacked, row-major weights for the selected projections")
            block.fp8 = FP8Projections(block, family, fast_accum) if enabled else None
        return enabled

    def pack(self) -> None:
        self.clear_graphs()
        for block in self.blocks:
            block.pack()

    def pack_kv(self) -> None:
        self.clear_graphs()
        for block in self.blocks:
            block.pack_kv()

    def unpack(self) -> None:
        self.clear_graphs()
        for block in self.blocks:
            block.unpack()

    def set(self, **flags: bool | str | None) -> None:
        self.clear_graphs()
        for block in self.blocks:
            for name, value in flags.items():
                setattr(block, name, value)

    def clear_graphs(self) -> None:
        self._graphs.clear()

    def compile(self, mode: str | None, *, preserve_rounding: bool = False, dynamic: bool | None = False) -> None:
        """Regionally compile the repeated block; one graph serves all of them.

        ``dynamic=None`` lets torch mark the text length dynamic after the second length it sees, so a prompt
        set with many lengths compiles about twice instead of once per length (False keeps static shapes).
        """
        self.clear_graphs()
        options = None
        if mode and preserve_rounding:
            options = torch._inductor.list_mode_options(mode) | {"emulate_precision_casts": True}
        for block in self.blocks:
            block._compiled_call_impl = None
            if mode:
                block.compile(mode=None if options else mode, options=options, dynamic=dynamic)
        self.clone_blocks = mode == "reduce-overhead"

    @torch.no_grad()
    def prepare_text(self, embeds: Tensor) -> Tensor:
        """Text fusion and projection depend on neither the timestep nor the image: run once per prompt."""
        return self.model.txt_in(self.model.text_fusion(embeds))

    @torch.no_grad()
    def prepare_rope(self, text_len: int, grid_h: int, grid_w: int, device: torch.device) -> Rope:
        ids = torch.zeros(text_len + grid_h * grid_w, 3, device=device)
        image = ids[text_len:].view(grid_h, grid_w, 3)
        image[..., 1] = torch.arange(grid_h, device=device)[:, None]
        image[..., 2] = torch.arange(grid_w, device=device)[None, :]
        return self.model.rotary_emb(ids)

    def _forward_body(self, latents: Tensor, text: Tensor, timestep: Tensor, rope: Rope,
                      cache: FirstBlockCache | None = None, *, use_fp8: bool = False) -> Tensor:
        model = self.model
        if self.clone_blocks:
            torch.compiler.cudagraph_mark_step_begin()
        temb = model.time_embed(timestep, dtype=latents.dtype)
        mod = model.time_mod_proj(F.gelu(temb, approximate="tanh"))
        text_exp = text.expand(latents.shape[0], -1, -1)
        h = torch.cat([text_exp, model.img_in(latents)], dim=1)
        run = self._run_fp8 if use_fp8 else self._run
        blocks = iter(self.blocks)
        if cache is not None:
            first = run(next(blocks), h, mod, rope)
            if cache.reusable(first - h):
                h = first + cache.rest
                blocks = iter(())
            else:
                h = first
        for block in blocks:
            h = run(block, h, mod, rope)
        if cache is not None and cache.accumulated == 0.0:
            cache.rest = h - first
        return model.final_layer(h[:, text_exp.shape[1] :], temb)

    @torch.no_grad()
    def __call__(self, latents: Tensor, text: Tensor, timestep: Tensor, rope: Rope,
                 cache: FirstBlockCache | None = None, *, use_fp8: bool = False) -> Tensor:
        """Velocity for packed image latents given ``prepare_text`` output."""
        if not self.use_cuda_graph or cache is not None or latents.device.type != "cuda":
            return self._forward_body(latents, text, timestep, rope, cache, use_fp8=use_fp8)
        key = (latents.shape[0], text.shape[1], latents.shape[1], use_fp8)
        entry = self._graphs.get(key)
        if entry is None:
            s_lat = latents.clone()
            s_txt = text.clone()
            s_t = timestep.clone()
            s_rope = (rope[0].clone(), rope[1].clone())
            # Warmup once on a side stream before capturing the whole 28-block forward (zero block clones).
            stream = torch.cuda.Stream()
            stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(stream):
                self._forward_body(s_lat, s_txt, s_t, s_rope, use_fp8=use_fp8)
            torch.cuda.current_stream().wait_stream(stream)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                s_out = self._forward_body(s_lat, s_txt, s_t, s_rope, use_fp8=use_fp8)
            self._graphs[key] = (graph, s_lat, s_txt, s_t, s_rope, s_out)
            return s_out.clone()
        graph, s_lat, s_txt, s_t, s_rope, s_out = entry
        s_lat.copy_(latents)
        s_txt.copy_(text)
        s_t.copy_(timestep)
        s_rope[0].copy_(rope[0])
        s_rope[1].copy_(rope[1])
        graph.replay()
        return s_out.clone()

    def _run(self, block: nn.Module, h: Tensor, mod: Tensor, rope: Rope) -> Tensor:
        out = block(h, mod, rope)
        return out.clone() if self.clone_blocks else out

    def _run_fp8(self, block: nn.Module, h: Tensor, mod: Tensor, rope: Rope) -> Tensor:
        out = block(h, mod, rope, use_fp8=True)
        return out.clone() if self.clone_blocks else out
