"""Single-frame Qwen-Image VAE decoder as an exact 2D network (BF16, same weights).

The stock decoder runs causal Conv3d layers on one frame: each temporal-kernel-3 conv pads two zero frames in
front, so only the last temporal weight slice meets data and the layer equals a Conv2d with ``W[:, :, -1]``.
``time_conv`` is skipped by the stock decoder for the first frame, so it is dropped here, not collapsed.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import torch
import torch.nn.functional as F
from torch import Tensor, nn


def conv2d(conv3d: nn.Conv3d) -> nn.Conv2d:
    kt, kh, kw = conv3d.kernel_size
    # Causal padding sits on `_padding`; the spatial entries are (left, right, top, bottom, front, back).
    left, _, top, _, front, _ = conv3d._padding
    if front != kt - 1 or conv3d.stride != (1, 1, 1):
        raise ValueError(f"not a causal unit-stride conv: {conv3d}")
    out = nn.Conv2d(conv3d.in_channels, conv3d.out_channels, (kh, kw), padding=(top, left),
                    device=conv3d.weight.device, dtype=conv3d.weight.dtype)
    out.weight = nn.Parameter(conv3d.weight[:, :, -1].detach().clone(), requires_grad=False)
    out.bias = nn.Parameter(conv3d.bias.detach().clone(), requires_grad=False)
    return out


class RMSNorm(nn.Module):
    """QwenImageRMS_norm for (B, C, H, W): FP32 L2 normalise over channels, then BF16 scale and gain."""

    def __init__(self, src: nn.Module) -> None:
        super().__init__()
        self.scale = src.scale
        self.gamma = nn.Parameter(src.gamma.detach().reshape(-1, 1, 1).clone(), requires_grad=False)

    def forward(self, x: Tensor) -> Tensor:
        return F.normalize(x.float(), dim=1).to(x.dtype) * self.scale * self.gamma


class Residual(nn.Module):
    def __init__(self, src: nn.Module) -> None:
        super().__init__()
        self.norm1, self.conv1 = RMSNorm(src.norm1), conv2d(src.conv1)
        self.norm2, self.conv2 = RMSNorm(src.norm2), conv2d(src.conv2)
        has_shortcut = not isinstance(src.conv_shortcut, nn.Identity)
        self.shortcut = conv2d(src.conv_shortcut) if has_shortcut else nn.Identity()

    def forward(self, x: Tensor) -> Tensor:
        h = self.shortcut(x)
        x = self.conv1(F.silu(self.norm1(x)))
        x = self.conv2(F.silu(self.norm2(x)))
        return x + h


class Attention(nn.Module):
    """Mid-block single-head spatial attention."""

    def __init__(self, src: nn.Module) -> None:
        super().__init__()
        self.norm = RMSNorm(src.norm)
        self.to_qkv = copy_conv(src.to_qkv)
        self.proj = copy_conv(src.proj)

    def forward(self, x: Tensor) -> Tensor:
        b, c, h, w = x.shape
        qkv = self.to_qkv(self.norm(x)).reshape(b, 1, c * 3, h * w).permute(0, 1, 3, 2).contiguous()
        q, k, v = qkv.chunk(3, dim=-1)
        out = F.scaled_dot_product_attention(q, k, v).squeeze(1).permute(0, 2, 1).reshape(b, c, h, w)
        return self.proj(out) + x


def copy_conv(src: nn.Conv2d) -> nn.Conv2d:
    out = nn.Conv2d(src.in_channels, src.out_channels, src.kernel_size, padding=src.padding,
                    device=src.weight.device, dtype=src.weight.dtype)
    out.weight = nn.Parameter(src.weight.detach().clone(), requires_grad=False)
    out.bias = nn.Parameter(src.bias.detach().clone(), requires_grad=False)
    return out


class Upsample(nn.Module):
    """Nearest-exact 2x then conv. An integer nearest upsample only copies values, so no FP32 round trip."""

    def __init__(self, conv: nn.Conv2d) -> None:
        super().__init__()
        self.conv = copy_conv(conv)

    def forward(self, x: Tensor) -> Tensor:
        return self.conv(F.interpolate(x, scale_factor=2.0, mode="nearest-exact"))


class Decoder2d(nn.Module):
    def __init__(self, vae: nn.Module) -> None:
        super().__init__()
        src = vae.decoder
        layers: list[nn.Module] = [conv2d(vae.post_quant_conv), conv2d(src.conv_in),
                                   Residual(src.mid_block.resnets[0])]
        for attn, res in zip(src.mid_block.attentions, src.mid_block.resnets[1:]):
            layers += [Attention(attn), Residual(res)]
        for up in src.up_blocks:
            layers += [Residual(r) for r in up.resnets]
            if up.upsamplers is not None:
                layers.append(Upsample(up.upsamplers[0].resample[1]))
        self.layers = nn.Sequential(*layers)
        self.norm_out = RMSNorm(src.norm_out)
        self.conv_out = conv2d(src.conv_out)

    def forward(self, z: Tensor) -> Tensor:
        return self.conv_out(F.silu(self.norm_out(self.layers(z)))).clamp(-1.0, 1.0)


def to_uint8(image: Tensor) -> Tensor:
    """(B, 3, H, W) in [-1, 1] to (B, H, W, 3) uint8, matching VaeImageProcessor + numpy_to_pil bit for bit."""
    # Stock denormalises in the decoder dtype, then scales and rounds (half to even) in FP32.
    unit = (image * 0.5 + 0.5).clamp(0, 1)
    return (unit.float() * 255).round().to(torch.uint8).permute(0, 2, 3, 1).contiguous()


class FastVAEDecoder:
    def __init__(self, vae: nn.Module, *, channels_last: bool = True, compile_mode: str | None = None) -> None:
        cfg = vae.config
        weight = vae.decoder.conv_in.weight
        self.device, self.dtype = weight.device, weight.dtype
        self.format = torch.channels_last if channels_last else torch.contiguous_format
        self.mean = torch.tensor(cfg.latents_mean, device=self.device, dtype=self.dtype).view(1, -1, 1, 1)
        # Same BF16 sequence as the pipeline: latents / (1 / std) + mean.
        self.inv_std = 1.0 / torch.tensor(cfg.latents_std).view(1, -1, 1, 1).to(self.device, self.dtype)
        self.net = Decoder2d(vae).eval().to(memory_format=self.format)
        self.compile_mode = compile_mode
        self.fn: Callable[..., Any] = self._decode_uint8
        if compile_mode:
            self.fn = torch.compile(self._decode_uint8, mode=compile_mode, dynamic=False)

    def denormalize(self, latents: Tensor) -> Tensor:
        """Unpacked (B, 16, 1, H, W) or (B, 16, H, W) pipeline latents to VAE input space."""
        if latents.ndim == 5:
            latents = latents[:, :, 0]
        return latents.to(self.dtype) / self.inv_std + self.mean

    def decode(self, z: Tensor) -> Tensor:
        """VAE-space (B, 16, H, W) latents to a clamped (B, 3, 8H, 8W) image."""
        return self.net(z.contiguous(memory_format=self.format))

    def _decode_uint8(self, z: Tensor) -> Tensor:
        return to_uint8(self.net(z))

    @torch.no_grad()
    def decode_uint8(self, z: Tensor) -> Tensor:
        """Decode and postprocess on the GPU; only uint8 pixels need to leave it."""
        if self.compile_mode == "reduce-overhead":
            torch.compiler.cudagraph_mark_step_begin()
        return self.fn(z.contiguous(memory_format=self.format))
