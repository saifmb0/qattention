"""Faithful Appendix-D SIDECAR Transformer (learned positional embeddings, d=128, H=4, D=32, 4L).

Distinct from Stage 1-4's RoPE `SidecarTransformer` (which stays frozen).
Supports FP32 (allow_tf32=False), FP16, BF16, and incremental cached KV reuse across
multi-pass Algorithm 1 / Algorithm 2 fallback rounds.
"""
from __future__ import annotations

import math
from typing import Callable

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.pragmatic.sidecar_trie import PAD_TOKEN_ID, VOCAB_SIZE


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.rms_norm(x, (x.shape[-1],), self.weight, self.eps)


class SidecarLearnedPosBlock(nn.Module):
    def __init__(self, d_model: int, n_heads: int, d_ff: int, eps: float = 1e-6):
        super().__init__()
        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.norm1 = RMSNorm(d_model, eps)
        self.qkv = nn.Linear(d_model, 3 * d_model, bias=False)
        self.o_proj = nn.Linear(d_model, d_model, bias=False)
        self.norm2 = RMSNorm(d_model, eps)
        self.gate_up = nn.Linear(d_model, 2 * d_ff, bias=False)
        self.down_proj = nn.Linear(d_ff, d_model, bias=False)

    def _mlp(self, x: torch.Tensor) -> torch.Tensor:
        u2 = self.norm2(x)
        g, up = self.gate_up(u2).chunk(2, dim=-1)
        return self.down_proj(F.silu(g) * up)

    def forward_train(self, x: torch.Tensor) -> torch.Tensor:
        B, S, D = x.shape
        u = self.norm1(x)
        q, k, v = self.qkv(u).view(B, S, 3, self.n_heads, self.head_dim).unbind(dim=2)
        ao = F.scaled_dot_product_attention(q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2), is_causal=True)
        x = x + self.o_proj(ao.transpose(1, 2).contiguous().view(B, S, D))
        return x + self._mlp(x)


class SidecarLearnedPosTransformer(nn.Module):
    """~1.13M-param decoder-only Transformer with learned positions per arXiv:2611.32855v1 App. D."""

    def __init__(
        self,
        vocab_size: int = VOCAB_SIZE,
        d_model: int = 128,
        n_layers: int = 4,
        n_heads: int = 4,
        d_ff: int = 384,
        max_seq_len: int = 128,
        tie_weights: bool = False,
        eps: float = 1e-6,
    ):
        super().__init__()
        self.vocab_size = vocab_size
        self.d_model = d_model
        self.n_layers = n_layers
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.d_ff = d_ff
        self.max_seq_len = max_seq_len
        self.tie_weights = tie_weights
        self.scale = 1.0 / math.sqrt(self.head_dim)

        self.embed = nn.Embedding(vocab_size, d_model, padding_idx=PAD_TOKEN_ID)
        self.pos_embed = nn.Embedding(max_seq_len, d_model)
        self.layers = nn.ModuleList([SidecarLearnedPosBlock(d_model, n_heads, d_ff, eps) for _ in range(n_layers)])
        self.final_norm = RMSNorm(d_model, eps)
        self.lm_head = nn.Linear(d_model, vocab_size, bias=False)
        if tie_weights:
            self.lm_head.weight = self.embed.weight

        self.apply(self._init_weights)

    def _init_weights(self, m: nn.Module):
        if isinstance(m, nn.Linear):
            nn.init.normal_(m.weight, mean=0.0, std=0.02)
        elif isinstance(m, nn.Embedding):
            nn.init.normal_(m.weight, mean=0.0, std=0.02)
            if m.padding_idx is not None:
                m.weight.data[m.padding_idx].zero_()

    def count_params(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        """Teacher-forced causal forward. input_ids: [B, S] -> logits [B, S, V]."""
        B, S = input_ids.shape
        pos = torch.arange(S, device=input_ids.device, dtype=torch.long).unsqueeze(0)
        x = self.embed(input_ids) + self.pos_embed(pos).to(self.embed.weight.dtype)
        for blk in self.layers:
            x = blk.forward_train(x)
        return self.lm_head(self.final_norm(x))

    @torch.no_grad()
    def prefill_kv(self, prefix_ids: torch.Tensor) -> tuple[list[torch.Tensor], list[torch.Tensor]]:
        """Prefill prefix [B, P] and return contiguous (k_prefs, v_prefs) per layer: [B, H, P, D]."""
        B, P = prefix_ids.shape
        pos = torch.arange(P, device=prefix_ids.device, dtype=torch.long).unsqueeze(0)
        x = self.embed(prefix_ids) + self.pos_embed(pos).to(self.embed.weight.dtype)
        k_prefs, v_prefs = [], []
        for blk in self.layers:
            u = blk.norm1(x)
            q, k, v = blk.qkv(u).view(B, P, 3, self.n_heads, self.head_dim).unbind(dim=2)
            q = q.transpose(1, 2)
            k = k.transpose(1, 2).contiguous()
            v = v.transpose(1, 2).contiguous()
            k_prefs.append(k)
            v_prefs.append(v)
            ao = F.scaled_dot_product_attention(q, k, v, is_causal=True)
            x = x + blk.o_proj(ao.transpose(1, 2).contiguous().view(B, P, self.d_model))
            x = x + blk._mlp(x)
        return k_prefs, v_prefs

    @torch.no_grad()
    def forward_tree_with_kv(
        self,
        tok_ids: torch.Tensor,
        pos_ids: torch.Tensor,
        attn_fn: Callable[[int, torch.Tensor, torch.Tensor, torch.Tensor], torch.Tensor],
    ) -> torch.Tensor:
        """Generic tree/fallback forward accepting a pluggable per-layer attention callback.

        Args:
            tok_ids: [B, N] or [T] int64 token IDs.
            pos_ids: matching shape int64 position IDs (prefix_len + depth).
            attn_fn(layer_idx, q, k, v) -> attn_out matching q's shape.
        """
        x = self.embed(tok_ids) + self.pos_embed(pos_ids).to(self.embed.weight.dtype)
        orig_shape = x.shape
        lead = orig_shape[:-1]
        for li, blk in enumerate(self.layers):
            u = blk.norm1(x)
            q, k, v = blk.qkv(u).view(*lead, 3, self.n_heads, self.head_dim).unbind(dim=-3)
            ao = attn_fn(li, q, k, v)
            x = x + blk.o_proj(ao.reshape(*lead, self.d_model))
            x = x + blk._mlp(x)
        return self.lm_head(self.final_norm(x))

    @torch.no_grad()
    def forward_single_path_causal(self, full_ids: torch.Tensor) -> torch.Tensor:
        """Ordinary causal forward on [B, S] returning logits [B, S, V] (reference cross-check)."""
        return self.forward(full_ids)
