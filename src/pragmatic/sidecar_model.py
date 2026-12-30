"""SIDECAR-1M Transformer (d=128, H=4, D=32, 4 layers) shared across train & serving."""
from __future__ import annotations

import math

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


def build_rope_cache(max_seq: int, head_dim: int, base: float = 10000.0, device=None, dtype=torch.float32):
    inv_freq = 1.0 / (base ** (torch.arange(0, head_dim, 2, device=device, dtype=torch.float32) / head_dim))
    pos = torch.arange(max_seq, device=device, dtype=torch.float32)
    freqs = torch.outer(pos, inv_freq)
    cos = torch.cat([freqs.cos(), freqs.cos()], dim=-1).to(dtype)
    sin = torch.cat([freqs.sin(), freqs.sin()], dim=-1).to(dtype)
    return cos, sin


def apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """x: [..., H, D], cos/sin: [..., D] broadcastable to [..., 1, D]."""
    x1, x2 = x[..., : x.shape[-1] // 2], x[..., x.shape[-1] // 2 :]
    rot = torch.cat((-x2, x1), dim=-1)
    return (x * cos.unsqueeze(-2)) + (rot * sin.unsqueeze(-2))


class SidecarBlock(nn.Module):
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

    def forward_train(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        """x: [B, S, d_model], causal self-attention."""
        B, S, D = x.shape
        u = self.norm1(x)
        qkv = self.qkv(u).view(B, S, 3, self.n_heads, self.head_dim)
        q, k, v = qkv.unbind(dim=2)
        q = apply_rope(q, cos[None, :S], sin[None, :S]).transpose(1, 2)  # [B, H, S, d]
        k = apply_rope(k, cos[None, :S], sin[None, :S]).transpose(1, 2)
        v = v.transpose(1, 2)
        attn_out = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        attn_out = attn_out.transpose(1, 2).contiguous().view(B, S, D)
        x = x + self.o_proj(attn_out)
        u2 = self.norm2(x)
        g, up = self.gate_up(u2).chunk(2, dim=-1)
        x = x + self.down_proj(F.silu(g) * up)
        return x


class SidecarTransformer(nn.Module):
    """~1.05M-param decoder-only Transformer matching arXiv:2611.32855 (Table 1 / App. D)."""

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
        self.layers = nn.ModuleList([SidecarBlock(d_model, n_heads, d_ff, eps) for _ in range(n_layers)])
        self.final_norm = RMSNorm(d_model, eps)
        self.lm_head = nn.Linear(d_model, vocab_size, bias=False)
        if tie_weights:
            self.lm_head.weight = self.embed.weight

        cos, sin = build_rope_cache(max_seq_len, self.head_dim)
        self.register_buffer("rope_cos", cos, persistent=False)
        self.register_buffer("rope_sin", sin, persistent=False)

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
        x = self.embed(input_ids)
        cos = self.rope_cos.to(x.dtype)
        sin = self.rope_sin.to(x.dtype)
        for blk in self.layers:
            x = blk.forward_train(x, cos, sin)
        return self.lm_head(self.final_norm(x))

    @torch.no_grad()
    def prefill_kv(self, prefix_ids: torch.Tensor):
        """Prefill prefix [B, P] and return contiguous (k_prefs, v_prefs) per layer: [B, H, P, D]."""
        B, P = prefix_ids.shape
        x = self.embed(prefix_ids)
        cos = self.rope_cos[:P].to(x.dtype)
        sin = self.rope_sin[:P].to(x.dtype)
        k_prefs, v_prefs = [], []
        for blk in self.layers:
            u = blk.norm1(x)
            qkv = blk.qkv(u).view(B, P, 3, self.n_heads, self.head_dim)
            q, k, v = qkv.unbind(dim=2)
            q = apply_rope(q, cos[None, :], sin[None, :]).transpose(1, 2)
            k = apply_rope(k, cos[None, :], sin[None, :]).transpose(1, 2).contiguous()
            v = v.transpose(1, 2).contiguous()
            k_prefs.append(k)
            v_prefs.append(v)
            ao = F.scaled_dot_product_attention(q, k, v, is_causal=True)
            x = x + blk.o_proj(ao.transpose(1, 2).contiguous().view(B, P, self.d_model))
            u2 = blk.norm2(x)
            g, up = blk.gate_up(u2).chunk(2, dim=-1)
            x = x + blk.down_proj(F.silu(g) * up)
        return k_prefs, v_prefs
