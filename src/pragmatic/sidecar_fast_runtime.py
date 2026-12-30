"""Stage 4 fast GPU runtime for SIDECAR-1M baselines and shared certification/beam loops.

Strengthens ALL independently released baselines cleanly & symmetrically:
  1. Topology-aware vectorized GPU mask construction (zero Python node loops):
     - `pad_varlen_parents_gpu` / `build_anc4_gpu`
     - `build_sdpa_mask_gpu` for batched `rel_sdpa`
     - `FlexDynamicMaskBuilder` (`BlockMask.from_kv_blocks` with persistent GPU buffers)
       for batched `rel_flex` with zero Dynamo recompilations
     - `build_spancast_bitmasks_gpu` for `rel_spancast` / `ctrl_split_dense_es`
     - `PagedKVPool` reusable paged KV buffers (eliminates per-call `torch.zeros`)
  2. Batched `run_forward_fast` across all 7 tree backends (single batched GPU call for
     `rel_sdpa` and `rel_flex`, vectorized KV scatter for paged backends, unchanged
     zero-scatter contiguous kernels for `ours_*`).
  3. GPU-native exact static skeleton certification `certify_static_skeleton_gpu`
     (100% GPU constrained log-softmax + 3-step depth propagation + gather all M items +
     `torch.topk`, copying only `[B, k]` int32 IDs to CPU).
  4. 100% GPU-resident optimized beam search `run_beam_gpu` + full-loop `BeamGraphRunner`
     (GPU `child_table`/`leaf_table`, zero per-step CPU syncs, single end-of-search readback,
     shared identically by `rel_beam_sdpa` AND `ctrl_beam_fused_custom`).
"""
from __future__ import annotations

import math

import numpy as np
import torch
import torch.nn.functional as F
from torch.nn.attention.flex_attention import BlockMask

from src.pragmatic.kernels.baselines import (
    beam_fused_attention_contig,
    fused_dense_tree_control,
    grouped_walk_fused_prefix_contig,
    spancast_dense_tree_part,
    triton_prefix_lse,
)
from src.pragmatic.kernels.dfs_compact_attention import (
    dfs_compact_single_tile_contig,
    dfs_compact_tree_part,
)
from src.pragmatic.sidecar_model import SidecarTransformer, apply_rope
from src.pragmatic.sidecar_trie import BOS_TOKEN_ID, CODEBOOK_SIZE


def pad_varlen_parents_gpu(
    parents_flat: torch.Tensor,
    cu_list: list[int],
    *,
    pad_to: int | None = None,
) -> tuple[torch.Tensor, int]:
    """Pack ragged [total] parents (root parent==0) into [B, N_pad] int32 on GPU.

    Padded slots receive parent=0 so they attend only to prefix + root (never NaN).
    """
    B = len(cu_list) - 1
    most = max(cu_list[r + 1] - cu_list[r] for r in range(B))
    n_pad = most if pad_to is None else max(most, pad_to)
    p2d = torch.zeros((B, n_pad), dtype=torch.int32, device=parents_flat.device)
    for r in range(B):
        c0, c1 = cu_list[r], cu_list[r + 1]
        nr = c1 - c0
        p2d[r, :nr].copy_(parents_flat[c0:c1])
    return p2d, most


def build_anc4_gpu(
    parents_2d: torch.Tensor,
    P: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Branchless GPU ancestor indices (a0..a3) in KV space [B, N] int32.

    Assumes root has parent=0 and tree depth <= 3 (all 4-level Semantic-ID tries).
    """
    B, N = parents_2d.shape
    p0 = torch.arange(N, device=parents_2d.device, dtype=torch.int32).unsqueeze(0).expand(B, -1)
    p1 = parents_2d
    p2 = parents_2d.gather(1, p1.long())
    p3 = parents_2d.gather(1, p2.long())
    return (
        (p0 + P).contiguous(),
        (p1 + P).contiguous(),
        (p2 + P).contiguous(),
        (p3 + P).contiguous(),
    )


def build_anc4_local_gpu(
    parents_2d: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Branchless GPU ancestor indices (l0..l3) in local tree space [B, N] int32."""
    B, N = parents_2d.shape
    p0 = torch.arange(N, device=parents_2d.device, dtype=torch.int32).unsqueeze(0).expand(B, -1)
    p1 = parents_2d
    p2 = parents_2d.gather(1, p1.long())
    p3 = parents_2d.gather(1, p2.long())
    return p0.contiguous(), p1.contiguous(), p2.contiguous(), p3.contiguous()


def build_sdpa_mask_gpu(
    a0: torch.Tensor,
    a1: torch.Tensor,
    a2: torch.Tensor,
    a3: torch.Tensor,
    P: int,
    *,
    pref_lens: torch.Tensor | None = None,
) -> torch.Tensor:
    """Vectorized [B, 1, N, P + N] bool attention mask on GPU (zero Python loops)."""
    B, N = a0.shape
    kv_len = P + N
    m = torch.zeros((B, 1, N, kv_len), dtype=torch.bool, device=a0.device)
    if P > 0:
        if pref_lens is None:
            m[:, :, :, :P] = True
        else:
            p_ok = torch.arange(P, device=a0.device, dtype=torch.int32).unsqueeze(0) < pref_lens.view(B, 1)
            m[:, :, :, :P] = p_ok.view(B, 1, 1, P)
    b_ar = torch.arange(B, device=a0.device).view(B, 1).expand(B, N)
    q_ar = torch.arange(N, device=a0.device).view(1, N).expand(B, N)
    m[b_ar, 0, q_ar, a0.long()] = True
    m[b_ar, 0, q_ar, a1.long()] = True
    m[b_ar, 0, q_ar, a2.long()] = True
    m[b_ar, 0, q_ar, a3.long()] = True
    return m


def build_spancast_bitmasks_gpu(
    parents_flat: torch.Tensor,
    cu_list: list[int],
    device: torch.device,
) -> torch.Tensor:
    """Vectorized GPU builder for packed int32 ancestor bitmasks [sum(N_r), NW].

    Produces bit-exact parity with `src.pragmatic.kernels.baselines.build_spancast_bitmasks`.
    """
    B = len(cu_list) - 1
    p2d, max_n = pad_varlen_parents_gpu(parents_flat, cu_list)
    nw = max(1, math.ceil(max_n / 32))
    l0, l1, l2, l3 = build_anc4_local_gpu(p2d)

    # Deduplicate ancestor indices so bitwise OR == addition in int64
    u0 = torch.ones_like(l0, dtype=torch.bool)
    u1 = l1 != l0
    u2 = (l2 != l1) & (l2 != l0)
    u3 = (l3 != l2) & (l3 != l1) & (l3 != l0)

    out64 = torch.zeros((B, max_n, nw), dtype=torch.int64, device=device)
    b_ar = torch.arange(B, device=device).view(B, 1).expand(B, max_n)
    q_ar = torch.arange(max_n, device=device).view(1, max_n).expand(B, max_n)
    one64 = torch.ones((), dtype=torch.int64, device=device)
    for anc, valid in ((l0, u0), (l1, u1), (l2, u2), (l3, u3)):
        bv = b_ar[valid]
        qv = q_ar[valid]
        av = anc[valid].long()
        w = av >> 5
        bit = one64 << (av & 31)
        out64.index_put_((bv, qv, w), bit, accumulate=True)

    out_i32 = out64.to(torch.int32)
    # Compact ragged rows back to [sum(N_r), NW] matching Spancast runtime contract
    if all((cu_list[r + 1] - cu_list[r]) == max_n for r in range(B)):
        return out_i32.reshape(B * max_n, nw).contiguous()
    total = cu_list[-1]
    packed = torch.empty((total, nw), dtype=torch.int32, device=device)
    for r in range(B):
        c0, c1 = cu_list[r], cu_list[r + 1]
        packed[c0:c1].copy_(out_i32[r, : c1 - c0])
    return packed


class FlexDynamicMaskBuilder:
    """Fast GPU BlockMask.from_kv_blocks builder with persistent buffers (zero Dynamo recompiles).

    Caches one persistent `(a0_buf, a1_buf, a2_buf, a3_buf)` + `mask_mod` closure per
    `(B, N_bucket, P)` key so `torch.compile(flex_attention)` never recompiles on changing
    dynamic tree topologies.
    """

    def __init__(self, device: torch.device, block_size: int = 128):
        self.device = device
        self.block_size = block_size
        self._buf_cache: dict[tuple[int, int, int], dict] = {}
        self._static_cache: dict[tuple[int, int, int], BlockMask] = {}

    def _get_slot(self, B: int, n_bucket: int, P: int) -> dict:
        key = (B, n_bucket, P)
        slot = self._buf_cache.get(key)
        if slot is not None:
            return slot
        BS = self.block_size
        kv_len = P + n_bucket
        n_qb = (n_bucket + BS - 1) // BS
        n_kvb = (kv_len + BS - 1) // BS
        n_pref_kvb = (P + BS - 1) // BS

        a0_buf = torch.zeros((B, n_bucket), dtype=torch.int32, device=self.device)
        a1_buf = torch.zeros((B, n_bucket), dtype=torch.int32, device=self.device)
        a2_buf = torch.zeros((B, n_bucket), dtype=torch.int32, device=self.device)
        a3_buf = torch.zeros((B, n_bucket), dtype=torch.int32, device=self.device)
        pl_buf = torch.full((B,), P, dtype=torch.int32, device=self.device)
        # Precompute invariant index tensors
        qb_of_q = (torch.arange(n_bucket, device=self.device) // BS).view(1, n_bucket, 1).expand(B, n_bucket, 4)
        b_idx = torch.arange(B, device=self.device).view(B, 1, 1).expand(B, n_bucket, 4)
        col_ids = torch.arange(n_kvb, device=self.device, dtype=torch.int32).view(1, 1, n_kvb).expand(B, n_qb, n_kvb)
        sentinel = torch.full_like(col_ids, n_kvb)

        def mask_mod(b, h, q_idx, kv_idx):
            return (
                (kv_idx < pl_buf[b])
                | (kv_idx == a0_buf[b, q_idx])
                | (kv_idx == a1_buf[b, q_idx])
                | (kv_idx == a2_buf[b, q_idx])
                | (kv_idx == a3_buf[b, q_idx])
            )

        slot = {
            "a0": a0_buf,
            "a1": a1_buf,
            "a2": a2_buf,
            "a3": a3_buf,
            "pl": pl_buf,
            "n_qb": n_qb,
            "n_kvb": n_kvb,
            "n_pref_kvb": n_pref_kvb,
            "kv_len": kv_len,
            "qb_of_q": qb_of_q,
            "b_idx": b_idx,
            "col_ids": col_ids,
            "sentinel": sentinel,
            "mask_mod": mask_mod,
        }
        self._buf_cache[key] = slot
        return slot

    def _pack_block_mask(self, slot: dict, B: int, n_bucket: int) -> BlockMask:
        BS = self.block_size
        n_qb, n_kvb = slot["n_qb"], slot["n_kvb"]
        blk_mask = torch.zeros((B, n_qb, n_kvb), dtype=torch.bool, device=self.device)
        if slot["n_pref_kvb"] > 0:
            blk_mask[:, :, : slot["n_pref_kvb"]] = True
        anc_kv = torch.stack([slot["a0"], slot["a1"], slot["a2"], slot["a3"]], dim=-1)
        kv_blk = (anc_kv // BS).long()
        blk_mask[slot["b_idx"], slot["qb_of_q"], kv_blk] = True

        kv_num_blocks = blk_mask.sum(dim=-1, dtype=torch.int32).unsqueeze(1).contiguous()
        masked_cols = torch.where(blk_mask, slot["col_ids"], slot["sentinel"])
        kv_indices, _ = torch.sort(masked_cols, dim=-1)
        kv_indices = kv_indices.clamp_max(n_kvb - 1).to(torch.int32).unsqueeze(1).contiguous()

        return BlockMask.from_kv_blocks(
            kv_num_blocks=kv_num_blocks,
            kv_indices=kv_indices,
            BLOCK_SIZE=BS,
            mask_mod=slot["mask_mod"],
            seq_lengths=(n_bucket, slot["kv_len"]),
        )

    def build_dynamic(
        self,
        a0: torch.Tensor,
        a1: torch.Tensor,
        a2: torch.Tensor,
        a3: torch.Tensor,
        P: int,
        *,
        pref_lens: torch.Tensor | None = None,
    ) -> BlockMask:
        """Update persistent buffers for `(B, n_bucket, P)` and build BlockMask on GPU."""
        B, n_bucket = a0.shape
        assert n_bucket % self.block_size == 0, f"n_bucket={n_bucket} must be multiple of {self.block_size}"
        slot = self._get_slot(B, n_bucket, P)
        slot["a0"].copy_(a0)
        slot["a1"].copy_(a1)
        slot["a2"].copy_(a2)
        slot["a3"].copy_(a3)
        if pref_lens is None:
            slot["pl"].fill_(P)
        else:
            slot["pl"].copy_(pref_lens)
        return self._pack_block_mask(slot, B, n_bucket)

    def get_static_broadcast(self, parents_1d: torch.Tensor, P: int) -> tuple[BlockMask, int]:
        """Build & cache a B=1 BlockMask for a static skeleton (broadcasts across any B)."""
        n = int(parents_1d.shape[0])
        n_bucket = math.ceil(n / self.block_size) * self.block_size
        key = (n, n_bucket, P)
        bm = self._static_cache.get(key)
        if bm is not None:
            return bm, n_bucket
        p_pad = torch.zeros((1, n_bucket), dtype=torch.int32, device=self.device)
        p_pad[0, :n].copy_(parents_1d)
        a0, a1, a2, a3 = build_anc4_gpu(p_pad, P)
        # Note: use a dedicated slot with B=1 that stays unmodified for static broadcast!
        BS = self.block_size
        kv_len = P + n_bucket
        n_qb = n_bucket // BS
        n_kvb = (kv_len + BS - 1) // BS
        n_pref_kvb = (P + BS - 1) // BS

        # Keep immutable 1D copies in static cache via closure (avoids vmap int+BatchedTensor mix!)
        s_a0, s_a1, s_a2, s_a3 = a0[0].clone(), a1[0].clone(), a2[0].clone(), a3[0].clone()
        blk_mask = torch.zeros((1, n_qb, n_kvb), dtype=torch.bool, device=self.device)
        if n_pref_kvb > 0:
            blk_mask[:, :, :n_pref_kvb] = True
        anc_kv = torch.stack([a0, a1, a2, a3], dim=-1)
        kv_blk = (anc_kv // BS).long()
        qb_of_q = (torch.arange(n_bucket, device=self.device) // BS).view(1, n_bucket, 1).expand(1, n_bucket, 4)
        b_idx = torch.zeros((1, n_bucket, 4), dtype=torch.long, device=self.device)
        blk_mask[b_idx, qb_of_q, kv_blk] = True
        kv_num_blocks = blk_mask.sum(dim=-1, dtype=torch.int32).unsqueeze(1).contiguous()
        col_ids = torch.arange(n_kvb, device=self.device, dtype=torch.int32).view(1, 1, n_kvb)
        masked_cols = torch.where(blk_mask, col_ids, torch.full_like(col_ids, n_kvb))
        kv_indices, _ = torch.sort(masked_cols, dim=-1)
        kv_indices = kv_indices.clamp_max(n_kvb - 1).to(torch.int32).unsqueeze(1).contiguous()

        def static_mask_mod(b, h, q_idx, kv_idx):
            return (
                (kv_idx < P)
                | (kv_idx == s_a0[q_idx])
                | (kv_idx == s_a1[q_idx])
                | (kv_idx == s_a2[q_idx])
                | (kv_idx == s_a3[q_idx])
            )

        bm = BlockMask.from_kv_blocks(
            kv_num_blocks=kv_num_blocks,
            kv_indices=kv_indices,
            BLOCK_SIZE=BS,
            mask_mod=static_mask_mod,
            seq_lengths=(n_bucket, kv_len),
        )
        self._static_cache[key] = bm
        return bm, n_bucket


class PagedKVPool:
    """Reusable paged KV buffer pool to avoid repeated `torch.zeros` allocations."""

    def __init__(self, n_layers: int, n_heads: int, head_dim: int, device: torch.device, dtype: torch.dtype, bs: int = 16):
        self.n_layers = n_layers
        self.n_heads = n_heads
        self.head_dim = head_dim
        self.device = device
        self.dtype = dtype
        self.bs = bs
        self.cap_B = 0
        self.cap_bpr = 0
        self.kv_caches: list[torch.Tensor] = []
        self.bt: torch.Tensor | None = None

    def ensure(self, B: int, max_seq: int) -> tuple[list[torch.Tensor], torch.Tensor]:
        bpr = math.ceil(max_seq / self.bs)
        if B > self.cap_B or bpr > self.cap_bpr:
            new_B = max(B, self.cap_B)
            new_bpr = max(bpr, self.cap_bpr)
            self.kv_caches = [
                torch.zeros((new_B * new_bpr, self.n_heads, self.bs, 2 * self.head_dim), device=self.device, dtype=self.dtype)
                for _ in range(self.n_layers)
            ]
            self.bt = torch.arange(new_B * new_bpr, device=self.device, dtype=torch.int32).view(new_B, new_bpr).contiguous()
            self.cap_B = new_B
            self.cap_bpr = new_bpr
        return self.kv_caches, self.bt[:B, :bpr].contiguous()

    def write_prefix(self, k_prefs: list[torch.Tensor], v_prefs: list[torch.Tensor], max_seq: int):
        B, H, P, D = k_prefs[0].shape
        kv_caches, bt = self.ensure(B, max_seq)
        pos_p = torch.arange(P, device=self.device)
        blk_p = bt[:, (pos_p // self.bs).long()].long()  # [B, P]
        inb_p = (pos_p % self.bs).long().unsqueeze(0).expand(B, P)
        for li in range(self.n_layers):
            kv = kv_caches[li]
            kv[blk_p, :, inb_p, :D] = k_prefs[li].transpose(1, 2)
            kv[blk_p, :, inb_p, D:] = v_prefs[li].transpose(1, 2)
        return kv_caches, bt


def _write_tree_kv_paged_vec(
    kv_cache: torch.Tensor,
    bt: torch.Tensor,
    k_tree: torch.Tensor,
    v_tree: torch.Tensor,
    cu_list: list[int],
    starts_list: list[int],
    bs: int = 16,
):
    """Vectorized paged KV scatter (single scatter per layer when uniform, minimal loop otherwise)."""
    D = k_tree.shape[2]
    B = len(cu_list) - 1
    n0 = cu_list[1] - cu_list[0]
    s0 = starts_list[0]
    if all((cu_list[r + 1] - cu_list[r]) == n0 and starts_list[r] == s0 for r in range(B)):
        pos = torch.arange(s0, s0 + n0, device=k_tree.device)
        bp = bt[:, (pos // bs).long()].long()  # [B, n0]
        ib = (pos % bs).long().unsqueeze(0).expand(B, n0)
        kv_cache[bp, :, ib, :D] = k_tree.view(B, n0, -1, D)
        kv_cache[bp, :, ib, D:] = v_tree.view(B, n0, -1, D)
    else:
        for r, sr in enumerate(starts_list):
            c0, c1 = cu_list[r], cu_list[r + 1]
            pos = torch.arange(sr, sr + (c1 - c0), device=k_tree.device)
            bp = bt[r, (pos // bs).long()].long()
            ib = (pos % bs).long()
            kv_cache[bp, :, ib, :D] = k_tree[c0:c1]
            kv_cache[bp, :, ib, D:] = v_tree[c0:c1]


@torch.no_grad()
def run_forward_fast(
    model: SidecarTransformer,
    backend: str,
    tok_ids: torch.Tensor,
    depths: torch.Tensor,
    parents: torch.Tensor,
    cu_t: torch.Tensor,
    cu_list: list[int],
    st_t: torch.Tensor,
    starts_list: list[int],
    k_prefs: list[torch.Tensor],
    v_prefs: list[torch.Tensor],
    most: int,
    *,
    anc_table=None,
    masks=None,
    kv_caches=None,
    bt=None,
    sdpa_mask_batched=None,
    flex_fn=None,
    flex_block_mask=None,
    n_pad: int | None = None,
    o1_buf=None,
    lse1_buf=None,
    out_buf=None,
    cos_all=None,
    sin_all=None,
    uniform_n: bool = False,
) -> torch.Tensor:
    """Fast batched forward pass across all 7 SIDECAR tree backends.

    For `rel_sdpa` and `rel_flex`, executes ONE batched GPU attention call per layer
    (zero per-sequence Python loops).
    """
    T = tok_ids.shape[0]
    B = len(cu_list) - 1
    H, D = model.n_heads, model.head_dim
    scale = model.scale
    bs = 16
    device = tok_ids.device

    if cos_all is None:
        if uniform_n:
            pos_ids = starts_list[0] + depths.long()
        else:
            pos_ids = torch.cat([starts_list[r] + depths[cu_list[r] : cu_list[r + 1]].long() for r in range(B)], dim=0)
        cos_all = model.rope_cos[pos_ids].to(torch.bfloat16)
        sin_all = model.rope_sin[pos_ids].to(torch.bfloat16)
    if out_buf is None:
        out_buf = torch.empty((T, H, D), device=device, dtype=torch.bfloat16)

    is_batched_attn = backend in ("rel_sdpa", "rel_flex")
    if is_batched_attn:
        P = k_prefs[0].shape[2]
        assert n_pad is not None
        # Precompute scatter indices for ragged -> [B, n_pad] only if needed
        if not uniform_n or n_pad != most:
            q_pad = torch.zeros((B, n_pad, H, D), device=device, dtype=torch.bfloat16)
            k_pad = torch.zeros((B, n_pad, H, D), device=device, dtype=torch.bfloat16)
            v_pad = torch.zeros((B, n_pad, H, D), device=device, dtype=torch.bfloat16)
        else:
            q_pad = k_pad = v_pad = None

    x = model.embed(tok_ids)
    for li, blk in enumerate(model.layers):
        u = blk.norm1(x)
        qkv = blk.qkv(u).view(T, 3, H, D)
        q, k, v = qkv.unbind(dim=1)
        q = apply_rope(q, cos_all, sin_all)
        k = apply_rope(k, cos_all, sin_all)

        if is_batched_attn:
            if uniform_n and n_pad == most:
                qb = q.view(B, most, H, D).transpose(1, 2)
                kb = k.view(B, most, H, D).transpose(1, 2)
                vb = v.view(B, most, H, D).transpose(1, 2)
            else:
                for r in range(B):
                    c0, c1 = cu_list[r], cu_list[r + 1]
                    nr = c1 - c0
                    q_pad[r, :nr].copy_(q[c0:c1])
                    k_pad[r, :nr].copy_(k[c0:c1])
                    v_pad[r, :nr].copy_(v[c0:c1])
                qb = q_pad.transpose(1, 2)
                kb = k_pad.transpose(1, 2)
                vb = v_pad.transpose(1, 2)

            kf = torch.cat([k_prefs[li], kb], dim=2)
            vf = torch.cat([v_prefs[li], vb], dim=2)
            if backend == "rel_sdpa":
                ao = F.scaled_dot_product_attention(qb, kf, vf, attn_mask=sdpa_mask_batched)
            else:
                ao = flex_fn(qb.contiguous(), kf.contiguous(), vf.contiguous(), block_mask=flex_block_mask)
            ao_t = ao.transpose(1, 2)
            if uniform_n and n_pad == most:
                out_buf.copy_(ao_t.reshape(T, H, D))
            else:
                for r in range(B):
                    c0, c1 = cu_list[r], cu_list[r + 1]
                    out_buf[c0:c1].copy_(ao_t[r, : c1 - c0])
        elif backend == "ours_dfs_single_tile_contig":
            dfs_compact_single_tile_contig(
                q, k_prefs[li], v_prefs[li], k.contiguous(), v.contiguous(),
                depths, anc_table, cu_t, st_t, out_buf, scale, most,
                bq=16, bk_pref=128, max_gs=4, num_warps=4,
            )
        elif backend == "ours_grouped_walk_contig":
            grouped_walk_fused_prefix_contig(
                q, k_prefs[li], v_prefs[li], k.contiguous(), v.contiguous(),
                parents, cu_t, st_t, out_buf, scale, most, 3,
                bq=16, gh=1, bk_pref=128, num_warps=4,
            )
        elif backend in ("rel_spancast", "ctrl_split_dense_es", "ctrl_split_dfs_sp32"):
            _write_tree_kv_paged_vec(kv_caches[li], bt, k, v, cu_list, starts_list, bs=bs)
            triton_prefix_lse(q, k_prefs[li], v_prefs[li], cu_t, st_t, o1_buf, lse1_buf, scale, most, bq=16, bk=32)
            if backend == "rel_spancast":
                spancast_dense_tree_part(q, kv_caches[li], bt, masks, cu_t, st_t, out_buf, scale, most, o1=o1_buf, lse1=lse1_buf, bq=16, bk=32, max_gs=4)
            elif backend == "ctrl_split_dense_es":
                fused_dense_tree_control(q, kv_caches[li], bt, masks, cu_t, st_t, out_buf, scale, most, o1=o1_buf, lse1=lse1_buf, bq=16, bk=32, max_gs=4)
            else:
                dfs_compact_tree_part(q, kv_caches[li], bt, depths, cu_t, st_t, out_buf, scale, most, o1=o1_buf, lse1=lse1_buf, anc_table=anc_table, bq=16, single_pass_32=True, max_gs=4)
        else:
            raise ValueError(f"unknown backend: {backend}")

        x = x + blk.o_proj(out_buf.view(T, model.d_model))
        u2 = blk.norm2(x)
        g, up = blk.gate_up(u2).chunk(2, dim=-1)
        x = x + blk.down_proj(F.silu(g) * up)
    return model.lm_head(model.final_norm(x))


@torch.no_grad()
def certify_static_skeleton_gpu(
    logits: torch.Tensor,
    gpu_tables: dict,
    *,
    k: int = 10,
    use_fp64: bool = True,
) -> tuple[torch.Tensor, torch.Tensor]:
    """100% GPU exact top-K certification on the static catalog skeleton.

    Args:
        logits: [B, N_skel, V] logits (or [B * N_skel, V] reshaped automatically).
        gpu_tables: dict returned by `SidecarCatalogTrie.build_gpu_tables(device)`.
    Returns:
        (top_items [B, k] int64, top_scores [B, k] float64/float32) still on GPU.
    """
    n_skel = gpu_tables["n_skel"]
    if logits.ndim == 2:
        B = logits.shape[0] // n_skel
        logits = logits.view(B, n_skel, -1)
    else:
        B = logits.shape[0]

    v_idx = gpu_tables["skel_vocab_idx"]  # [N_skel, 256]
    adm = gpu_tables["skel_adm_mask"]     # [N_skel, 256]
    work_dtype = torch.float64 if use_fp64 else torch.float32
    neg_inf = -1e300 if use_fp64 else -1e30

    # Fast exact gather: [B, N_skel, 256]
    idx_exp = v_idx.unsqueeze(0).expand(B, -1, -1)
    sub = torch.gather(logits, 2, idx_exp).to(work_dtype)
    sub_m = sub.masked_fill(~adm.unsqueeze(0), neg_inf)
    lps = sub_m - torch.logsumexp(sub_m, dim=-1, keepdim=True)  # [B, N_skel, 256]

    # Propagate exact cumulative log-prob across depths 1 -> 2 -> 3
    node_lp = torch.zeros((B, n_skel), dtype=work_dtype, device=logits.device)
    for idxs, pars, codes in gpu_tables["skel_depth_tables"]:
        if idxs.numel() == 0:
            continue
        edge_lp = lps[:, pars, codes]
        node_lp[:, idxs] = node_lp[:, pars] + edge_lp

    # Gather exact score for every catalog item m in [0, M)
    item_dfs = gpu_tables["skel_item_dfs"]
    item_code = gpu_tables["skel_item_code"]
    item_scores = node_lp[:, item_dfs] + lps[:, item_dfs, item_code]  # [B, M]
    top_scores, top_items = torch.topk(item_scores, k=k, dim=-1)
    return top_items, top_scores


@torch.no_grad()
def run_beam_gpu(
    model: SidecarTransformer,
    gpu_tables: dict,
    k_prefs: list[torch.Tensor],
    v_prefs: list[torch.Tensor],
    beam_w: int,
    *,
    use_custom_triton: bool,
    k_out: int = 10,
    bufs: dict | None = None,
) -> torch.Tensor:
    """100% GPU-resident 4-step constrained beam search (ZERO per-step CPU syncs!).

    Uses identical GPU `child_table`/`leaf_table` bookkeeping and pre-allocated KV buffers
    for both `rel_beam_sdpa` (`use_custom_triton=False`) and `ctrl_beam_fused_custom` (`True`).
    Returns `[B, k_out]` int32 item IDs on GPU (caller issues ONE `.cpu()` sync).
    """
    B, H, P, D = k_prefs[0].shape
    L = model.n_layers
    device = k_prefs[0].device
    dtype = torch.bfloat16
    adm_mask_t = gpu_tables["adm_mask"]
    child_table = gpu_tables["child_table"]
    leaf_table = gpu_tables["leaf_table"]

    if bufs is None:
        bufs = {
            "kb": [torch.empty((B, beam_w, H, 4, D), device=device, dtype=dtype) for _ in range(L)],
            "vb": [torch.empty((B, beam_w, H, 4, D), device=device, dtype=dtype) for _ in range(L)],
            "ao": torch.empty((B, beam_w, H, D), device=device, dtype=dtype),
            "kb_tmp": torch.empty((B, beam_w, H, 4, D), device=device, dtype=dtype),
            "vb_tmp": torch.empty((B, beam_w, H, 4, D), device=device, dtype=dtype),
            "beam_toks": torch.empty((B, beam_w), device=device, dtype=torch.long),
            "beam_nodes": torch.empty((B, beam_w), device=device, dtype=torch.long),
            "beam_scores": torch.empty((B, beam_w), device=device, dtype=torch.float32),
        }

    # Initialize step-0 single root beam on GPU
    btoks = bufs["beam_toks"]
    bnodes = bufs["beam_nodes"]
    bscores = bufs["beam_scores"]
    btoks[:, 0].fill_(BOS_TOKEN_ID)
    bnodes[:, 0].zero_()
    bscores[:, 0].zero_()

    cur_w = 1
    for step in range(4):
        W = cur_w
        x = model.embed(btoks[:, :W])
        pos = P + step
        cos = model.rope_cos[pos : pos + 1].to(dtype)
        sin = model.rope_sin[pos : pos + 1].to(dtype)
        ao = bufs["ao"][:, :W]
        for li, blk in enumerate(model.layers):
            u = blk.norm1(x)
            qkv = blk.qkv(u).view(B, W, 3, H, D)
            q, k, v = qkv.unbind(dim=2)
            q1, q2 = q[..., : D // 2], q[..., D // 2 :]
            q = (q * cos) + (torch.cat((-q2, q1), dim=-1) * sin)
            k1, k2 = k[..., : D // 2], k[..., D // 2 :]
            k = (k * cos) + (torch.cat((-k2, k1), dim=-1) * sin)
            q = q.contiguous()

            kb_slot = bufs["kb"][li]
            vb_slot = bufs["vb"][li]
            kb_slot[:, :W, :, step, :].copy_(k)
            vb_slot[:, :W, :, step, :].copy_(v)
            kb = kb_slot[:, :W, :, : step + 1, :]
            vb = vb_slot[:, :W, :, : step + 1, :]

            if use_custom_triton:
                beam_fused_attention_contig(
                    q, k_prefs[li], v_prefs[li], kb.contiguous(), vb.contiguous(),
                    ao, model.scale, bw=16, bk_pref=128,
                )
            else:
                kp_e = k_prefs[li].unsqueeze(1).expand(B, W, H, P, D)
                vp_e = v_prefs[li].unsqueeze(1).expand(B, W, H, P, D)
                kf = torch.cat([kp_e, kb], dim=3).reshape(B * W, H, P + step + 1, D)
                vf = torch.cat([vp_e, vb], dim=3).reshape(B * W, H, P + step + 1, D)
                ao_s = F.scaled_dot_product_attention(q.reshape(B * W, H, 1, D), kf, vf)
                ao.copy_(ao_s.view(B, W, H, D))

            x = x + blk.o_proj(ao.view(B, W, model.d_model))
            u2 = blk.norm2(x)
            g, up = blk.gate_up(u2).chunk(2, dim=-1)
            x = x + blk.down_proj(F.silu(g) * up)

        logits = model.lm_head(model.final_norm(x))[:, :, step * CODEBOOK_SIZE : (step + 1) * CODEBOOK_SIZE].float()
        nodes_cur = bnodes[:, :W]
        logp = F.log_softmax(logits.masked_fill(~adm_mask_t[nodes_cur], -1e9), dim=-1)
        cand = (bscores[:, :W].unsqueeze(-1) + logp).view(B, W * CODEBOOK_SIZE)
        k_keep = min(beam_w if step < 3 else k_out, W * CODEBOOK_SIZE)
        top_s, top_idx = torch.topk(cand, k=k_keep, dim=-1)
        parent_w = top_idx >> 8  # // 256
        code = top_idx & 255     # % 256
        parent_node = torch.gather(nodes_cur, 1, parent_w)

        if step < 3:
            next_nodes = child_table[parent_node, code].long()
            # Gather beam KV cache slices without dynamic reallocation
            ie = parent_w[:, :, None, None, None].expand(B, k_keep, H, step + 1, D)
            kb_tmp = bufs["kb_tmp"][:, :k_keep, :, : step + 1, :]
            vb_tmp = bufs["vb_tmp"][:, :k_keep, :, : step + 1, :]
            for li in range(L):
                torch.gather(bufs["kb"][li][:, :W, :, : step + 1, :], 1, ie, out=kb_tmp)
                bufs["kb"][li][:, :k_keep, :, : step + 1, :].copy_(kb_tmp)
                torch.gather(bufs["vb"][li][:, :W, :, : step + 1, :], 1, ie, out=vb_tmp)
                bufs["vb"][li][:, :k_keep, :, : step + 1, :].copy_(vb_tmp)
            bnodes[:, :k_keep].copy_(next_nodes)
            bscores[:, :k_keep].copy_(top_s)
            btoks[:, :k_keep].copy_(step * CODEBOOK_SIZE + code)
            cur_w = k_keep
        else:
            return leaf_table[parent_node, code].contiguous()


class BeamGraphRunner:
    """Captures the ENTIRE 4-step GPU-resident beam search (incl. bookkeeping!) in one CUDA Graph."""

    def __init__(
        self,
        model: SidecarTransformer,
        gpu_tables: dict,
        B: int,
        P: int,
        beam_w: int,
        *,
        use_custom_triton: bool,
        k_out: int = 10,
    ):
        self.model = model
        self.gpu_tables = gpu_tables
        self.B = B
        self.P = P
        self.beam_w = beam_w
        self.use_custom_triton = use_custom_triton
        self.k_out = k_out

        L, H, D = model.n_layers, model.n_heads, model.head_dim
        device = next(model.parameters()).device
        dtype = torch.bfloat16

        self.kp_in = [torch.zeros((B, H, P, D), device=device, dtype=dtype) for _ in range(L)]
        self.vp_in = [torch.zeros((B, H, P, D), device=device, dtype=dtype) for _ in range(L)]
        self.bufs = {
            "kb": [torch.empty((B, beam_w, H, 4, D), device=device, dtype=dtype) for _ in range(L)],
            "vb": [torch.empty((B, beam_w, H, 4, D), device=device, dtype=dtype) for _ in range(L)],
            "ao": torch.empty((B, beam_w, H, D), device=device, dtype=dtype),
            "kb_tmp": torch.empty((B, beam_w, H, 4, D), device=device, dtype=dtype),
            "vb_tmp": torch.empty((B, beam_w, H, 4, D), device=device, dtype=dtype),
            "beam_toks": torch.empty((B, beam_w), device=device, dtype=torch.long),
            "beam_nodes": torch.empty((B, beam_w), device=device, dtype=torch.long),
            "beam_scores": torch.empty((B, beam_w), device=device, dtype=torch.float32),
        }
        self.out_ids = torch.empty((B, k_out), device=device, dtype=torch.int32)

        # Warmup & capture
        for _ in range(3):
            out = run_beam_gpu(
                model, gpu_tables, self.kp_in, self.vp_in, beam_w,
                use_custom_triton=use_custom_triton, k_out=k_out, bufs=self.bufs,
            )
            self.out_ids.copy_(out)
        torch.cuda.synchronize()
        self.graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph):
            out = run_beam_gpu(
                model, gpu_tables, self.kp_in, self.vp_in, beam_w,
                use_custom_triton=use_custom_triton, k_out=k_out, bufs=self.bufs,
            )
            self.out_ids.copy_(out)
        torch.cuda.synchronize()

    def load_kv(self, k_prefs: list[torch.Tensor], v_prefs: list[torch.Tensor]):
        for li in range(self.model.n_layers):
            self.kp_in[li].copy_(k_prefs[li])
            self.vp_in[li].copy_(v_prefs[li])

    def run_replay(self) -> torch.Tensor:
        self.graph.replay()
        return self.out_ids
