"""Qwen3-VL text path for Krea 2 prompts: same weights and BF16 math as the stock call, less work.

Stock Krea2Pipeline pads every prompt to ``[prefix | prompt | PAD... | suffix]`` (546 tokens), numbers positions
over real tokens only, and masks the PAD keys. Attention is causal, so dropping the middle padding leaves every real
token's output unchanged, and padding *after* the suffix cannot influence real tokens. That gives static, bucketed,
mask-free shapes. Only hidden states up to the last tap are needed, so later layers and the final norm are skipped.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import torch
import torch.nn.functional as F
from torch import Tensor, nn

MAX_SEQUENCE_LENGTH = 512


class TextStack(nn.Module):
    """The decoder layers up to the last tapped hidden state, without Hugging Face dispatch overhead."""

    def __init__(self, language_model: nn.Module, taps: tuple[int, ...], depth: int, gqa: bool = True) -> None:
        super().__init__()
        self.embed = language_model.embed_tokens
        self.layers = nn.ModuleList(language_model.layers[:depth])
        self.norm = language_model.norm if depth == len(language_model.layers) else None
        # hidden_states[i] is the output of layer i - 1 (0 is the embedding).
        self.taps = tuple(taps)
        self.gqa = gqa

    def attention(self, attn: nn.Module, x: Tensor, cos: Tensor, sin: Tensor) -> Tensor:
        shape = (*x.shape[:-1], -1, attn.head_dim)
        q = attn.q_norm(attn.q_proj(x).view(shape)).transpose(1, 2)
        k = attn.k_norm(attn.k_proj(x).view(shape)).transpose(1, 2)
        v = attn.v_proj(x).view(shape).transpose(1, 2)
        q = q * cos + rotate_half(q) * sin
        k = k * cos + rotate_half(k) * sin
        if not self.gqa:
            k = k.repeat_interleave(attn.num_key_value_groups, dim=1)
            v = v.repeat_interleave(attn.num_key_value_groups, dim=1)
        out = F.scaled_dot_product_attention(q, k, v, is_causal=True, enable_gqa=self.gqa)
        return attn.o_proj(out.transpose(1, 2).flatten(2))

    def forward(self, input_ids: Tensor, cos: Tensor, sin: Tensor) -> Tensor:
        """Return (B, L, num_taps, D)."""
        h = self.embed(input_ids)
        states = []
        for i, layer in enumerate(self.layers, 1):
            h = h + self.attention(layer.self_attn, layer.input_layernorm(h), cos, sin)
            h = h + layer.mlp(layer.post_attention_layernorm(h))
            if i in self.taps:
                states.append(h)
        if self.norm is not None:
            h = self.norm(h)  # ablation only: the stock model computes it and never uses it here
        return torch.stack(states, dim=2)


def rotate_half(x: Tensor) -> Tensor:
    first, second = x.chunk(2, dim=-1)
    return torch.cat((-second, first), dim=-1)


class FastTextEncoder:
    """Encode prompts to the (1, T, num_taps, D) features the DiT consumes, padding removed.

    ``bucket`` right-pads token ids to a multiple (0 keeps exact lengths). Prompts are cached by string.
    """

    def __init__(self, pipe: Any, *, bucket: int = 64, compile_mode: str | None = None,
                 truncate: bool = True, gqa: bool = True) -> None:
        model = pipe.text_encoder
        language = model.language_model
        taps = tuple(pipe.text_encoder_select_layers)
        depth = max(taps) if truncate else len(language.layers)
        self.stack = TextStack(language, taps, depth, gqa).eval()
        self.rotary = language.rotary_emb
        self.tokenizer = pipe.tokenizer
        self.prefix = pipe.prompt_template_encode_prefix
        self.suffix = pipe.prompt_template_encode_suffix
        self.start = pipe.prompt_template_encode_start_idx
        self.max_prefix_prompt = MAX_SEQUENCE_LENGTH + self.start - pipe.prompt_template_encode_num_suffix_tokens
        self.pad_id = self.tokenizer.pad_token_id or 0
        self.device = language.embed_tokens.weight.device
        self.bucket = bucket
        self.compile_mode = compile_mode
        self.fn: Callable[..., Any] = self.stack
        if compile_mode:
            self.fn = torch.compile(self.stack, mode=compile_mode, dynamic=False)
        self.cache: dict[str, Tensor] = {}
        self._rope: dict[tuple[int, int], tuple[Tensor, Tensor]] = {}

    def tokenize(self, prompt: str) -> list[int]:
        """The stock ids with the middle padding removed."""
        head = self.tokenizer(self.prefix + prompt, truncation=True, max_length=self.max_prefix_prompt).input_ids
        return list(head) + list(self.tokenizer(self.suffix).input_ids)

    def rope(self, batch: int, length: int) -> tuple[Tensor, Tensor]:
        if (batch, length) not in self._rope:
            position = torch.arange(length, device=self.device).expand(3, batch, length)
            probe = self.stack.embed.weight[:1]
            cos, sin = self.rotary(probe, position)
            self._rope[batch, length] = cos.unsqueeze(1).clone(), sin.unsqueeze(1).clone()
        return self._rope[batch, length]

    @torch.no_grad()
    def encode_batch(self, prompts: list[str]) -> list[Tensor]:
        """Run the prompts in one forward (uncached). Right padding is exact under causal attention."""
        ids = [self.tokenize(p) for p in prompts]
        length = max(map(len, ids))
        if self.bucket:
            length = -(-length // self.bucket) * self.bucket
        tokens = torch.tensor([row + [self.pad_id] * (length - len(row)) for row in ids], device=self.device)
        cos, sin = self.rope(len(prompts), length)
        if self.compile_mode == "reduce-overhead":
            torch.compiler.cudagraph_mark_step_begin()
        states = self.fn(tokens, cos, sin)
        # Slicing then cloning also detaches the result from CUDA-graph output buffers.
        return [states[i : i + 1, self.start : len(row)].clone() for i, row in enumerate(ids)]

    def encode(self, prompt: str) -> Tensor:
        if prompt not in self.cache:
            self.cache[prompt] = self.encode_batch([prompt])[0]
        return self.cache[prompt]

    def clear_cache(self) -> None:
        self.cache.clear()
