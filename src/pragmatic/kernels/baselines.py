"""Matched baseline and ablation attention kernels for Phase 2 & 3.

All paged-KV kernels share the exact Spancast KV cache format:
  kv_cache: [num_blocks, KVH, block_size, 2 * D]  (K at [..., :D], V at [..., D:])
  block_table: [B, max_blocks] int32
  cu: [B + 1] int32 sequence token offsets
  start: [B] int32 prefix lengths per sequence

Comparators:
  1. `spancast_dense_tree_part`   : Exact Spancast `_tree_part` (bitmask, dense tree, fused merge).
  2. `spancast_tree_window`       : Exact Spancast `_tree_window` (unrolled popcount, dense tree).
  3. `fused_dense_tree_control`   : CAUSAL CONTROL — identical DFS depth/prefix/merge/grid as
                                    `dfs_compact_tree_part`, differing ONLY in scanning all N tree
                                    keys instead of compacted U_t.
  4. `grouped_walk_fused`         : Author-built Grouped Walk adapted to paged KV + fused merge.
  5. `gpu_qattention_fused`       : GPU-resident `_build_unions` + QAttention + fused merge
                                    (direct ablation against bitmap-free `dfs_compact`).
  6. `fstattention_control`       : Faithful adaptation of `austinsilveria/fstattention`
                                    (block-unique ancestor gather + leaf self-attn + prefix loop).
"""
from __future__ import annotations

import math

import torch
import triton
import triton.language as tl

from src.pragmatic.kernels.dfs_compact_attention import _compute_dfs_group_meta


def build_spancast_bitmasks(parents_list: list[list[int]], device: torch.device) -> torch.Tensor:
    """Build packed int32 ancestor bitmasks [sum(N_r), NW] matching Spancast runtime."""
    max_n = max(len(p) for p in parents_list)
    nw = max(1, math.ceil(max_n / 32))
    total = sum(len(p) for p in parents_list)
    out = torch.zeros((total, nw), dtype=torch.int32)
    off = 0
    for p in parents_list:
        anc = [1]
        for i in range(1, len(p)):
            anc.append(anc[p[i]] | (1 << i))
        for i, b in enumerate(anc):
            for w in range(nw):
                val = (b >> (32 * w)) & 0xFFFFFFFF
                if val >= 0x80000000:
                    val -= 0x100000000
                out[off + i, w] = val
        off += len(p)
    return out.to(device)


# ---------------------------------------------------------------------------
# 1. Exact Spancast `_tree_part` (extended optionally with HAS_PREFIX/WRITE_LSE)
# ---------------------------------------------------------------------------

@triton.jit
def _spancast_tree_part_kernel(
    q, kv, bt, masks, cu, start, o1, lse1, out, lse_out, scale,
    bt_stride, kv_b, kv_h, kv_n, q_t, q_h, o_t, o_h, lse_h, lo_t,
    GQ: tl.constexpr, GS: tl.constexpr, NS: tl.constexpr, D: tl.constexpr,
    BS: tl.constexpr, BQ: tl.constexpr, BK: tl.constexpr, NB: tl.constexpr, NW: tl.constexpr,
    HAS_PREFIX: tl.constexpr, WRITE_LSE: tl.constexpr,
    HAS_PARTIAL_D: tl.constexpr = False, D_TILE: tl.constexpr = 0,
):
    r = tl.program_id(0); gs = tl.program_id(1); g = gs // NS; sub = gs % NS; b = tl.program_id(2)
    c0 = tl.load(cu + r); n = tl.load(cu + r + 1) - c0; s0 = tl.load(start + r)
    R: tl.constexpr = BQ * GS; row = tl.arange(0, R)
    i = b * BQ + row // GS; jh = sub * GS + (row % GS); h = g * GQ + jh
    live = (i < n) & (jh < GQ); t = c0 + i; qa = s0 + i
    DT: tl.constexpr = D_TILE if HAS_PARTIAL_D else D
    d = tl.arange(0, DT)
    qt = tl.load(q + t[:, None] * q_t + h[:, None] * q_h + d[None, :], mask=live[:, None], other=0.0)
    if HAS_PARTIAL_D:
        qt1 = tl.load(q + t[:, None] * q_t + h[:, None] * q_h + DT + d[None, :], mask=live[:, None], other=0.0)
    m = tl.full((R,), -1e30, tl.float32); l = tl.zeros((R,), tl.float32)
    acc = tl.zeros((R, DT), tl.float32)
    if HAS_PARTIAL_D:
        acc1 = tl.zeros((R, DT), tl.float32)
    for k0 in range(0, NB, BK):
        j = k0 + tl.arange(0, BK); p = s0 + j; ok = j < n
        off = tl.load(bt + r * bt_stride + p // BS, mask=ok, other=0).to(tl.int64) * kv_b + g * kv_h + (p % BS) * kv_n
        kt = tl.load(kv + off[:, None] + d[None, :], mask=ok[:, None], other=0.0)
        sc = tl.dot(qt, tl.trans(kt))
        if HAS_PARTIAL_D:
            kt1 = tl.load(kv + off[:, None] + DT + d[None, :], mask=ok[:, None], other=0.0)
            sc = sc + tl.dot(qt1, tl.trans(kt1))
        sc = sc * scale
        wd = tl.load(masks + t * NW + k0 // BK, mask=live, other=0)
        vis = ok[None, :] & (p[None, :] <= qa[:, None]) & (((wd[:, None] >> (j % BK)[None, :]) & 1) != 0)
        sc = tl.where(vis, sc, -float("inf"))
        mn = tl.maximum(m, tl.max(sc, 1)); a = tl.exp(m - mn); w = tl.where(vis, tl.exp(sc - mn[:, None]), 0.0)
        vt = tl.load(kv + off[:, None] + D + d[None, :], mask=ok[:, None], other=0.0)
        acc = acc * a[:, None] + tl.dot(w.to(vt.dtype), vt)
        if HAS_PARTIAL_D:
            vt1 = tl.load(kv + off[:, None] + D + DT + d[None, :], mask=ok[:, None], other=0.0)
            acc1 = acc1 * a[:, None] + tl.dot(w.to(vt1.dtype), vt1)
        l = l * a + tl.sum(w, 1); m = mn
    inv_l = 1.0 / tl.where(live, l, 1.0)
    if HAS_PREFIX:
        l1 = tl.load(lse1 + h * lse_h + t, mask=live, other=0.0)
        x1 = tl.load(o1 + t[:, None] * o_t + h[:, None] * o_h + d[None, :], mask=live[:, None], other=0.0).to(tl.float32)
        l2 = m + tl.log(tl.where(live, l, 1.0)); mx = tl.maximum(l1, l2)
        a1 = tl.exp(l1 - mx); a2 = tl.exp(l2 - mx)
        inv_s = 1.0 / (a1 + a2)
        res = (x1 * a1[:, None] + acc * inv_l[:, None] * a2[:, None]) * inv_s[:, None]
        tl.store(out + t[:, None] * o_t + h[:, None] * o_h + d[None, :], res.to(out.dtype.element_ty), mask=live[:, None])
        if HAS_PARTIAL_D:
            x1_1 = tl.load(o1 + t[:, None] * o_t + h[:, None] * o_h + DT + d[None, :], mask=live[:, None], other=0.0).to(tl.float32)
            res1 = (x1_1 * a1[:, None] + acc1 * inv_l[:, None] * a2[:, None]) * inv_s[:, None]
            tl.store(out + t[:, None] * o_t + h[:, None] * o_h + DT + d[None, :], res1.to(out.dtype.element_ty), mask=live[:, None])
        if WRITE_LSE:
            tl.store(lse_out + h * lo_t + t, mx + tl.log(a1 + a2), mask=live)
    else:
        res = acc * inv_l[:, None]
        tl.store(out + t[:, None] * o_t + h[:, None] * o_h + d[None, :], res.to(out.dtype.element_ty), mask=live[:, None])
        if HAS_PARTIAL_D:
            res1 = acc1 * inv_l[:, None]
            tl.store(out + t[:, None] * o_t + h[:, None] * o_h + DT + d[None, :], res1.to(out.dtype.element_ty), mask=live[:, None])
        if WRITE_LSE:
            tl.store(lse_out + h * lo_t + t, m + tl.log(tl.where(live, l, 1.0)), mask=live)


def spancast_dense_tree_part(
    q, kv_cache, block_table, masks, cu, start, out, scale, most,
    *, o1=None, lse1=None, lse_out=None, bq=16, bk=32, max_gs=4, num_warps=4,
):
    T, H, D = q.shape
    _, KVH, BS, _ = kv_cache.shape
    has_partial_d = D == 512
    d_tile = 256 if has_partial_d else D
    NB = math.ceil(most / bk) * bk
    GQ = H // KVH
    GS = min(triton.next_power_of_2(GQ), max_gs)
    NS = math.ceil(GQ / GS)
    has_prefix = o1 is not None and lse1 is not None
    write_lse = lse_out is not None
    _spancast_tree_part_kernel[(cu.shape[0] - 1, KVH * NS, math.ceil(most / bq))](
        q, kv_cache, block_table, masks, cu, start,
        o1 if has_prefix else out, lse1 if has_prefix else masks,
        out, lse_out if write_lse else masks, scale,
        block_table.stride(0), kv_cache.stride(0), kv_cache.stride(1), kv_cache.stride(2),
        q.stride(0), q.stride(1), out.stride(0), out.stride(1),
        lse1.stride(0) if has_prefix else 0, lse_out.stride(0) if write_lse else 0,
        GQ=GQ, GS=GS, NS=NS, D=D, BS=BS, BQ=bq, BK=bk, NB=NB, NW=masks.shape[1],
        HAS_PREFIX=has_prefix, WRITE_LSE=write_lse,
        HAS_PARTIAL_D=has_partial_d, D_TILE=d_tile, num_warps=num_warps,
        num_stages=1 if has_partial_d else 2,
    )
    return out


# ---------------------------------------------------------------------------
# 2. Exact Spancast `_tree_window`
# ---------------------------------------------------------------------------

@triton.jit
def _spancast_tree_window_kernel(
    q, kv, bt, masks, cu, start, out, scale, window,
    bt_stride, kv_b, kv_h, kv_n, q_t, q_h, o_t, o_h,
    GQ: tl.constexpr, GS: tl.constexpr, NS: tl.constexpr, D: tl.constexpr,
    BS: tl.constexpr, BQ: tl.constexpr, BK: tl.constexpr, NB: tl.constexpr, NW: tl.constexpr,
):
    r = tl.program_id(0); gs = tl.program_id(1); g = gs // NS; sub = gs % NS; b = tl.program_id(2)
    c0 = tl.load(cu + r); n = tl.load(cu + r + 1) - c0; s0 = tl.load(start + r)
    R: tl.constexpr = BQ * GS; row = tl.arange(0, R)
    i = b * BQ + row // GS; jh = sub * GS + (row % GS); h = g * GQ + jh
    live = (i < n) & (jh < GQ); t = c0 + i; qa = s0 + i
    d = tl.arange(0, D)
    qt = tl.load(q + t[:, None] * q_t + h[:, None] * q_h + d[None, :], mask=live[:, None], other=0.0)
    bits = tl.zeros((R,), tl.int32)
    for w in tl.static_range(NW):
        wd = tl.load(masks + t * NW + w, mask=live, other=0)
        for k in tl.static_range(32):
            bits += ((wd >> k) & 1) * ((w * 32 + k) <= i)
    lb = tl.maximum(s0 + bits - window, 0); lo = tl.min(tl.where(live, lb, s0)) // BK * BK
    m = tl.full((R,), -1e30, tl.float32); l = tl.zeros((R,), tl.float32); acc = tl.zeros((R, D), tl.float32)
    for k0 in range(lo, s0, BK):
        p = k0 + tl.arange(0, BK); ok = p < s0
        off = tl.load(bt + r * bt_stride + p // BS, mask=ok, other=0).to(tl.int64) * kv_b + g * kv_h + (p % BS) * kv_n
        kt = tl.load(kv + off[:, None] + d[None, :], mask=ok[:, None], other=0.0)
        sc = tl.dot(qt, tl.trans(kt)) * scale
        vis = ok[None, :] & (p[None, :] >= lb[:, None]) & live[:, None]
        sc = tl.where(vis, sc, -float("inf")); mn = tl.maximum(m, tl.max(sc, 1)); a = tl.exp(m - mn)
        wgt = tl.where(vis, tl.exp(sc - mn[:, None]), 0.0)
        vt = tl.load(kv + off[:, None] + D + d[None, :], mask=ok[:, None], other=0.0)
        acc = acc * a[:, None] + tl.dot(wgt.to(vt.dtype), vt); l = l * a + tl.sum(wgt, 1); m = mn
    for k0 in range(0, NB, BK):
        j = k0 + tl.arange(0, BK); p = s0 + j; ok = j < n
        off = tl.load(bt + r * bt_stride + p // BS, mask=ok, other=0).to(tl.int64) * kv_b + g * kv_h + (p % BS) * kv_n
        kt = tl.load(kv + off[:, None] + d[None, :], mask=ok[:, None], other=0.0)
        sc = tl.dot(qt, tl.trans(kt)) * scale
        wd = tl.load(masks + t * NW + k0 // BK, mask=live, other=0)
        vis = ok[None, :] & (p[None, :] <= qa[:, None]) & (((wd[:, None] >> (j % BK)[None, :]) & 1) != 0)
        sc = tl.where(vis, sc, -float("inf")); mn = tl.maximum(m, tl.max(sc, 1)); a = tl.exp(m - mn)
        wgt = tl.where(vis, tl.exp(sc - mn[:, None]), 0.0)
        vt = tl.load(kv + off[:, None] + D + d[None, :], mask=ok[:, None], other=0.0)
        acc = acc * a[:, None] + tl.dot(wgt.to(vt.dtype), vt); l = l * a + tl.sum(wgt, 1); m = mn
    res = acc / tl.where(live, l, 1.0)[:, None]
    tl.store(out + t[:, None] * o_t + h[:, None] * o_h + d[None, :], res.to(out.dtype.element_ty), mask=live[:, None])


def spancast_tree_window(q, kv_cache, block_table, masks, cu, start, out, scale, most, window, *, bq=16, bk=32, max_gs=4, num_warps=4):
    T, H, D = q.shape; _, KVH, BS, _ = kv_cache.shape
    NB = math.ceil(most / bk) * bk
    GQ = H // KVH; GS = min(triton.next_power_of_2(GQ), max_gs); NS = math.ceil(GQ / GS)
    _spancast_tree_window_kernel[(cu.shape[0] - 1, KVH * NS, math.ceil(most / bq))](
        q, kv_cache, block_table, masks, cu, start, out, scale, window,
        block_table.stride(0), kv_cache.stride(0), kv_cache.stride(1), kv_cache.stride(2),
        q.stride(0), q.stride(1), out.stride(0), out.stride(1),
        GQ=GQ, GS=GS, NS=NS, D=D, BS=BS, BQ=bq, BK=bk, NB=NB, NW=masks.shape[1], num_warps=num_warps,
    )
    return out


# ---------------------------------------------------------------------------
# 3. Fused Dense-Tree Control (CAUSAL CONTROL: identical merge/grid/DFS, NO compaction)
# ---------------------------------------------------------------------------

@triton.jit
def _fused_dense_tree_control_kernel(
    q, kv, bt, masks, cu, start, o1, lse1, out, lse_out, scale,
    bt_stride, kv_b, kv_h, kv_n, q_t, q_h, o_t, o_h, lse_h, lo_t,
    GQ: tl.constexpr, GS: tl.constexpr, NS: tl.constexpr, D: tl.constexpr,
    BS: tl.constexpr, BQ: tl.constexpr, BK: tl.constexpr, NW: tl.constexpr,
    HAS_PREFIX: tl.constexpr, WRITE_LSE: tl.constexpr,
    HAS_PARTIAL_D: tl.constexpr = False, D_TILE: tl.constexpr = 0,
):
    """Causal control: exact same merge, grid, GQA packing, and dynamic stop at s + BQ,
    but scans ALL tree keys [0 .. s + BQ) densely without ancestor compaction."""
    r = tl.program_id(0); gs = tl.program_id(1); g = gs // NS; sub = gs % NS; b_idx = tl.program_id(2)
    c0 = tl.load(cu + r); n = tl.load(cu + r + 1) - c0; s0 = tl.load(start + r)
    s = b_idx * BQ
    if s >= n:
        return
    R: tl.constexpr = BQ * GS; row = tl.arange(0, R)
    qi = row // GS; jh = sub * GS + (row % GS); h = g * GQ + jh
    i = s + qi; live = (i < n) & (jh < GQ); t = c0 + i; qa = s0 + i
    DT: tl.constexpr = D_TILE if HAS_PARTIAL_D else D
    d = tl.arange(0, DT)
    qt = tl.load(q + t[:, None] * q_t + h[:, None] * q_h + d[None, :], mask=live[:, None], other=0.0)
    if HAS_PARTIAL_D:
        qt1 = tl.load(q + t[:, None] * q_t + h[:, None] * q_h + DT + d[None, :], mask=live[:, None], other=0.0)
    m = tl.full((R,), -1e30, tl.float32); l = tl.zeros((R,), tl.float32)
    acc = tl.zeros((R, DT), tl.float32)
    if HAS_PARTIAL_D:
        acc1 = tl.zeros((R, DT), tl.float32)
    k_end = tl.minimum(s + BQ, n)
    for k0 in range(0, k_end, BK):
        j = k0 + tl.arange(0, BK); p = s0 + j; ok = j < k_end
        off = tl.load(bt + r * bt_stride + p // BS, mask=ok, other=0).to(tl.int64) * kv_b + g * kv_h + (p % BS) * kv_n
        kt = tl.load(kv + off[:, None] + d[None, :], mask=ok[:, None], other=0.0)
        sc = tl.dot(qt, tl.trans(kt))
        if HAS_PARTIAL_D:
            kt1 = tl.load(kv + off[:, None] + DT + d[None, :], mask=ok[:, None], other=0.0)
            sc = sc + tl.dot(qt1, tl.trans(kt1))
        sc = sc * scale
        wd = tl.load(masks + t * NW + k0 // BK, mask=live, other=0)
        vis = live[:, None] & ok[None, :] & (p[None, :] <= qa[:, None]) & (((wd[:, None] >> (j % BK)[None, :]) & 1) != 0)
        sc = tl.where(vis, sc, -float("inf"))
        mn = tl.maximum(m, tl.max(sc, 1)); a = tl.exp(m - mn); w = tl.where(vis, tl.exp(sc - mn[:, None]), 0.0)
        vt = tl.load(kv + off[:, None] + D + d[None, :], mask=ok[:, None], other=0.0)
        acc = acc * a[:, None] + tl.dot(w.to(vt.dtype), vt)
        if HAS_PARTIAL_D:
            vt1 = tl.load(kv + off[:, None] + D + DT + d[None, :], mask=ok[:, None], other=0.0)
            acc1 = acc1 * a[:, None] + tl.dot(w.to(vt1.dtype), vt1)
        l = l * a + tl.sum(w, 1); m = mn
    inv_l = 1.0 / tl.where(live, l, 1.0)
    if HAS_PREFIX:
        l1 = tl.load(lse1 + h * lse_h + t, mask=live, other=0.0)
        x1 = tl.load(o1 + t[:, None] * o_t + h[:, None] * o_h + d[None, :], mask=live[:, None], other=0.0).to(tl.float32)
        l2 = m + tl.log(tl.where(live, l, 1.0)); mx = tl.maximum(l1, l2)
        a1 = tl.exp(l1 - mx); a2 = tl.exp(l2 - mx)
        inv_s = 1.0 / (a1 + a2)
        res = (x1 * a1[:, None] + acc * inv_l[:, None] * a2[:, None]) * inv_s[:, None]
        tl.store(out + t[:, None] * o_t + h[:, None] * o_h + d[None, :], res.to(out.dtype.element_ty), mask=live[:, None])
        if HAS_PARTIAL_D:
            x1_1 = tl.load(o1 + t[:, None] * o_t + h[:, None] * o_h + DT + d[None, :], mask=live[:, None], other=0.0).to(tl.float32)
            res1 = (x1_1 * a1[:, None] + acc1 * inv_l[:, None] * a2[:, None]) * inv_s[:, None]
            tl.store(out + t[:, None] * o_t + h[:, None] * o_h + DT + d[None, :], res1.to(out.dtype.element_ty), mask=live[:, None])
        if WRITE_LSE:
            tl.store(lse_out + h * lo_t + t, mx + tl.log(a1 + a2), mask=live)
    else:
        tl.store(out + t[:, None] * o_t + h[:, None] * o_h + d[None, :], (acc * inv_l[:, None]).to(out.dtype.element_ty), mask=live[:, None])
        if HAS_PARTIAL_D:
            tl.store(out + t[:, None] * o_t + h[:, None] * o_h + DT + d[None, :], (acc1 * inv_l[:, None]).to(out.dtype.element_ty), mask=live[:, None])
        if WRITE_LSE:
            tl.store(lse_out + h * lo_t + t, m + tl.log(tl.where(live, l, 1.0)), mask=live)


def fused_dense_tree_control(
    q, kv_cache, block_table, masks, cu, start, out, scale, most,
    *, o1=None, lse1=None, lse_out=None, bq=16, bk=32, max_gs=4, num_warps=4,
):
    T, H, D = q.shape; _, KVH, BS, _ = kv_cache.shape
    has_partial_d = D == 512
    d_tile = 256 if has_partial_d else D
    GQ = H // KVH; GS = min(triton.next_power_of_2(GQ), max_gs); NS = math.ceil(GQ / GS)
    has_prefix = o1 is not None and lse1 is not None
    write_lse = lse_out is not None
    _fused_dense_tree_control_kernel[(cu.shape[0] - 1, KVH * NS, math.ceil(most / bq))](
        q, kv_cache, block_table, masks, cu, start,
        o1 if has_prefix else out, lse1 if has_prefix else masks,
        out, lse_out if write_lse else masks, scale,
        block_table.stride(0), kv_cache.stride(0), kv_cache.stride(1), kv_cache.stride(2),
        q.stride(0), q.stride(1), out.stride(0), out.stride(1),
        lse1.stride(0) if has_prefix else 0, lse_out.stride(0) if write_lse else 0,
        GQ=GQ, GS=GS, NS=NS, D=D, BS=BS, BQ=bq, BK=bk, NW=masks.shape[1],
        HAS_PREFIX=has_prefix, WRITE_LSE=write_lse,
        HAS_PARTIAL_D=has_partial_d, D_TILE=d_tile, num_warps=num_warps,
        num_stages=1 if has_partial_d else 2,
    )
    return out


# ---------------------------------------------------------------------------
# 4. Grouped Walk Paged + Fused Merge
# ---------------------------------------------------------------------------

@triton.jit
def _grouped_walk_fused_kernel(
    q, kv, bt, parents, cu, start, o1, lse1, out, lse_out, scale,
    bt_stride, kv_b, kv_h, kv_n, q_t, q_h, o_t, o_h, lse_h, lo_t,
    HQ: tl.constexpr, HKV: tl.constexpr, D: tl.constexpr, BS: tl.constexpr,
    BQ: tl.constexpr, GH: tl.constexpr, MAX_DEPTH: tl.constexpr,
    HAS_PREFIX: tl.constexpr, WRITE_LSE: tl.constexpr,
):
    r = tl.program_id(0)
    hg = tl.program_id(1)
    b_idx = tl.program_id(2)
    c0 = tl.load(cu + r); n = tl.load(cu + r + 1) - c0; s0 = tl.load(start + r)
    s = b_idx * BQ
    if s >= n:
        return
    loc = s + tl.arange(0, BQ)
    valid = loc < n
    head_base = hg * GH
    heads = head_base + tl.arange(0, GH)
    kv_head = head_base // (HQ // HKV)
    d = tl.arange(0, D)
    t = c0 + loc
    qt = tl.load(q + t[:, None, None] * q_t + heads[None, :, None] * q_h + d[None, None, :],
                 mask=valid[:, None, None], other=0.0).to(tl.float32)
    m = tl.full((BQ, GH), -1e30, tl.float32)
    l = tl.zeros((BQ, GH), tl.float32)
    acc = tl.zeros((BQ, GH, D), tl.float32)
    cur = loc.to(tl.int32)
    prev = tl.full((BQ,), -1, tl.int32)
    active = valid
    step = 0
    while (step < MAX_DEPTH + 1) & (tl.sum(active.to(tl.int32), 0) > 0):
        p = s0 + cur
        off = tl.load(bt + r * bt_stride + p // BS, mask=active, other=0).to(tl.int64) * kv_b + kv_head * kv_h + (p % BS) * kv_n
        kt = tl.load(kv + off[:, None] + d[None, :], mask=active[:, None], other=0.0).to(tl.float32)
        vt = tl.load(kv + off[:, None] + D + d[None, :], mask=active[:, None], other=0.0).to(tl.float32)
        sc = tl.sum(qt * kt[:, None, :], axis=2) * scale
        sc = tl.where(active[:, None], sc, -float("inf"))
        mn = tl.maximum(m, sc)
        a = tl.where(valid[:, None], tl.exp(m - mn), 0.0)
        w = tl.where(active[:, None], tl.exp(sc - mn), 0.0)
        l = l * a + w
        acc = acc * a[:, :, None] + w[:, :, None] * vt[:, None, :]
        m = mn
        prev = cur
        cur = tl.load(parents + c0 + cur, mask=active, other=0)
        active = valid & (cur != prev)
        step += 1
    inv_l = 1.0 / tl.where(valid[:, None], l, 1.0)
    if HAS_PREFIX:
        l1 = tl.load(lse1 + heads[None, :] * lse_h + t[:, None], mask=valid[:, None], other=0.0)
        x1 = tl.load(o1 + t[:, None, None] * o_t + heads[None, :, None] * o_h + d[None, None, :],
                     mask=valid[:, None, None], other=0.0).to(tl.float32)
        l2 = m + tl.log(tl.where(valid[:, None], l, 1.0))
        mx = tl.maximum(l1, l2)
        a1 = tl.exp(l1 - mx); a2 = tl.exp(l2 - mx)
        res = (x1 * a1[:, :, None] + acc * inv_l[:, :, None] * a2[:, :, None]) / (a1 + a2)[:, :, None]
        tl.store(out + t[:, None, None] * o_t + heads[None, :, None] * o_h + d[None, None, :],
                 res.to(out.dtype.element_ty), mask=valid[:, None, None])
        if WRITE_LSE:
            tl.store(lse_out + heads[None, :] * lo_t + t[:, None], mx + tl.log(a1 + a2), mask=valid[:, None])
    else:
        res = acc * inv_l[:, :, None]
        tl.store(out + t[:, None, None] * o_t + heads[None, :, None] * o_h + d[None, None, :],
                 res.to(out.dtype.element_ty), mask=valid[:, None, None])
        if WRITE_LSE:
            tl.store(lse_out + heads[None, :] * lo_t + t[:, None], m + tl.log(tl.where(valid[:, None], l, 1.0)), mask=valid[:, None])


def grouped_walk_fused(
    q, kv_cache, block_table, parents, cu, start, out, scale, most, max_depth,
    *, o1=None, lse1=None, lse_out=None, bq=8, gh=None, num_warps=4,
):
    T, H, D = q.shape; _, KVH, BS, _ = kv_cache.shape
    gq = H // KVH
    if gh is None:
        gh = min(gq, 4)
    has_prefix = o1 is not None and lse1 is not None
    write_lse = lse_out is not None
    _grouped_walk_fused_kernel[(cu.shape[0] - 1, H // gh, math.ceil(most / bq))](
        q, kv_cache, block_table, parents, cu, start,
        o1 if has_prefix else out, lse1 if has_prefix else parents,
        out, lse_out if write_lse else parents, scale,
        block_table.stride(0), kv_cache.stride(0), kv_cache.stride(1), kv_cache.stride(2),
        q.stride(0), q.stride(1), out.stride(0), out.stride(1),
        lse1.stride(0) if has_prefix else 0, lse_out.stride(0) if write_lse else 0,
        HQ=H, HKV=KVH, D=D, BS=BS, BQ=bq, GH=gh, MAX_DEPTH=max_depth,
        HAS_PREFIX=has_prefix, WRITE_LSE=write_lse, num_warps=num_warps,
    )
    return out


# ---------------------------------------------------------------------------
# 5. GPU-Resident Bitmap QAttention + Fused Merge (ablation vs DFS-compact)
# ---------------------------------------------------------------------------

@triton.jit
def _gpu_build_unions_paged(
    parents, cu, keys_out, bits_out, lens_out,
    MAX_GROUPS: tl.constexpr, NN: tl.constexpr, BQ: tl.constexpr,
    MAX_UNION: tl.constexpr, REPEAT: tl.constexpr,
):
    r = tl.program_id(0)
    g_id = tl.program_id(1)
    c0 = tl.load(cu + r); n = tl.load(cu + r + 1) - c0
    row = tl.arange(0, BQ)
    col = tl.arange(0, NN)
    q_local = g_id * BQ + row
    active = q_local < n
    cur = tl.where(active, q_local, 0)
    visited = tl.full((BQ, NN), False, tl.int1)
    steps = 0
    while (steps < NN) & (tl.sum(active.to(tl.int32), 0) > 0):
        visited = visited | (active[:, None] & (cur[:, None] == col[None, :]))
        par = tl.load(parents + c0 + cur, mask=active, other=0)
        active = active & (par != cur)
        cur = par
        steps += 1
    union = tl.sum(visited.to(tl.int32), axis=0) > 0
    length = tl.sum(union.to(tl.int32), axis=0)
    rank = tl.cumsum(union.to(tl.int32), axis=0) - 1
    local = tl.sum(tl.where(visited, (tl.full((BQ, 1), 1, tl.int64) << row[:, None]), 0), axis=0)
    word = local * REPEAT
    base = (r * MAX_GROUPS + g_id) * MAX_UNION
    tl.store(keys_out + base + rank, col, mask=union & (col < n))
    tl.store(bits_out + base + rank, word, mask=union & (col < n))
    tl.store(lens_out + r * MAX_GROUPS + g_id, length)


@triton.jit
def _gpu_qattention_fused_kernel(
    q, kv, bt, keys, bits, lens, cu, start, o1, lse1, out, lse_out, scale,
    bt_stride, kv_b, kv_h, kv_n, q_t, q_h, o_t, o_h, lse_h, lo_t,
    MAX_GROUPS: tl.constexpr, MAX_UNION: tl.constexpr,
    GQ: tl.constexpr, GS: tl.constexpr, NS: tl.constexpr, D: tl.constexpr,
    BS: tl.constexpr, BQ: tl.constexpr, BK: tl.constexpr,
    HAS_PREFIX: tl.constexpr, WRITE_LSE: tl.constexpr,
):
    r = tl.program_id(0); gs = tl.program_id(1); g = gs // NS; sub = gs % NS; g_id = tl.program_id(2)
    c0 = tl.load(cu + r); n = tl.load(cu + r + 1) - c0; s0 = tl.load(start + r)
    s = g_id * BQ
    if s >= n:
        return
    R: tl.constexpr = BQ * GS; row = tl.arange(0, R)
    qi = row // GS; jh = sub * GS + (row % GS); h = g * GQ + jh
    i = s + qi; live = (i < n) & (jh < GQ); t = c0 + i
    bit_row = (row % GS) * BQ + qi  # head-major bit layout matching REPEAT
    d = tl.arange(0, D)
    qt = tl.load(q + t[:, None] * q_t + h[:, None] * q_h + d[None, :], mask=live[:, None], other=0.0)
    length = tl.load(lens + r * MAX_GROUPS + g_id)
    base = (r * MAX_GROUPS + g_id) * MAX_UNION
    m = tl.full((R,), -1e30, tl.float32); l = tl.zeros((R,), tl.float32); acc = tl.zeros((R, D), tl.float32)
    for k0 in range(0, length, BK):
        idx = k0 + tl.arange(0, BK); ok = idx < length
        key_local = tl.load(keys + base + idx, mask=ok, other=0)
        word = tl.load(bits + base + idx, mask=ok, other=0)
        p = s0 + key_local
        off = tl.load(bt + r * bt_stride + p // BS, mask=ok, other=0).to(tl.int64) * kv_b + g * kv_h + (p % BS) * kv_n
        kt = tl.load(kv + off[:, None] + d[None, :], mask=ok[:, None], other=0.0)
        sc = tl.dot(qt, tl.trans(kt)) * scale
        vis = live[:, None] & ok[None, :] & (((tl.full((), 1, tl.int64) << bit_row[:, None]) & word[None, :]) != 0)
        sc = tl.where(vis, sc, -float("inf"))
        mn = tl.maximum(m, tl.max(sc, 1)); a = tl.exp(m - mn); w = tl.where(vis, tl.exp(sc - mn[:, None]), 0.0)
        vt = tl.load(kv + off[:, None] + D + d[None, :], mask=ok[:, None], other=0.0)
        acc = acc * a[:, None] + tl.dot(w.to(vt.dtype), vt); l = l * a + tl.sum(w, 1); m = mn
    inv_l = 1.0 / tl.where(live, l, 1.0)
    if HAS_PREFIX:
        l1 = tl.load(lse1 + h * lse_h + t, mask=live, other=0.0)
        x1 = tl.load(o1 + t[:, None] * o_t + h[:, None] * o_h + d[None, :], mask=live[:, None], other=0.0).to(tl.float32)
        l2 = m + tl.log(tl.where(live, l, 1.0)); mx = tl.maximum(l1, l2)
        a1 = tl.exp(l1 - mx); a2 = tl.exp(l2 - mx)
        res = (x1 * a1[:, None] + acc * inv_l[:, None] * a2[:, None]) / (a1 + a2)[:, None]
        tl.store(out + t[:, None] * o_t + h[:, None] * o_h + d[None, :], res.to(out.dtype.element_ty), mask=live[:, None])
        if WRITE_LSE:
            tl.store(lse_out + h * lo_t + t, mx + tl.log(a1 + a2), mask=live)
    else:
        tl.store(out + t[:, None] * o_t + h[:, None] * o_h + d[None, :], (acc * inv_l[:, None]).to(out.dtype.element_ty), mask=live[:, None])
        if WRITE_LSE:
            tl.store(lse_out + h * lo_t + t, m + tl.log(tl.where(live, l, 1.0)), mask=live)


def prepare_gpu_qattention_meta(parents: torch.Tensor, cu: torch.Tensor, most: int, *, bq=16, gs=4):
    assert bq * gs <= 64, "int64 visibility bitmap requires BQ * GS <= 64"
    b = cu.shape[0] - 1
    max_groups = math.ceil(most / bq)
    nn_pow = max(16, triton.next_power_of_2(most))
    keys = torch.empty((b, max_groups, nn_pow), device=parents.device, dtype=torch.int32)
    bits = torch.empty((b, max_groups, nn_pow), device=parents.device, dtype=torch.int64)
    lens = torch.empty((b, max_groups), device=parents.device, dtype=torch.int32)
    repeat = sum(1 << (h * bq) for h in range(gs))
    _gpu_build_unions_paged[(b, max_groups)](
        parents, cu, keys, bits, lens,
        MAX_GROUPS=max_groups, NN=nn_pow, BQ=bq, MAX_UNION=nn_pow, REPEAT=repeat, num_warps=4,
    )
    return keys, bits, lens


def gpu_qattention_fused(
    q, kv_cache, block_table, keys, bits, lens, cu, start, out, scale, most,
    *, o1=None, lse1=None, lse_out=None, bq=16, bk=32, max_gs=4, num_warps=4,
):
    T, H, D = q.shape; _, KVH, BS, _ = kv_cache.shape
    GQ = H // KVH; GS = min(triton.next_power_of_2(GQ), max_gs); NS = math.ceil(GQ / GS)
    has_prefix = o1 is not None and lse1 is not None
    write_lse = lse_out is not None
    _gpu_qattention_fused_kernel[(cu.shape[0] - 1, KVH * NS, math.ceil(most / bq))](
        q, kv_cache, block_table, keys, bits, lens, cu, start,
        o1 if has_prefix else out, lse1 if has_prefix else lens,
        out, lse_out if write_lse else lens, scale,
        block_table.stride(0), kv_cache.stride(0), kv_cache.stride(1), kv_cache.stride(2),
        q.stride(0), q.stride(1), out.stride(0), out.stride(1),
        lse1.stride(0) if has_prefix else 0, lse_out.stride(0) if write_lse else 0,
        MAX_GROUPS=keys.shape[1], MAX_UNION=keys.shape[2],
        GQ=GQ, GS=GS, NS=NS, D=D, BS=BS, BQ=bq, BK=bk,
        HAS_PREFIX=has_prefix, WRITE_LSE=write_lse, num_warps=num_warps,
    )
    return out


# ---------------------------------------------------------------------------
# 6. Faithful FSTAttention Control (austinsilveria/fstattention)
# ---------------------------------------------------------------------------

def build_fst_inputs(parents: list[int], block_m: int = 16, max_anc: int = 64, device="cuda"):
    """Build exact FSTAttention inputs (unique block ancestors + mask + leaf self-indices)."""
    n = len(parents)
    # Build strict ancestor sets per node.
    strict_anc = []
    for i in range(n):
        anc = []
        if i > 0:
            cur = parents[i]
            while True:
                anc.append(cur)
                if cur == 0:
                    break
                cur = parents[cur]
        strict_anc.append(set(anc))

    num_blocks = math.ceil(n / block_m)
    anc_idx = torch.full((num_blocks, max_anc), -1, dtype=torch.int32)
    anc_mask = torch.zeros((num_blocks, block_m, max_anc), dtype=torch.bool)
    leaf_idx = torch.full((num_blocks, block_m), -1, dtype=torch.int32)
    for b in range(num_blocks):
        s = b * block_m
        e = min(s + block_m, n)
        unq = set()
        for i in range(s, e):
            unq |= strict_anc[i]
        unq_list = sorted(unq)
        if len(unq_list) > max_anc:
            raise ValueError(f"FSTAttention block {b} needs {len(unq_list)} > max_anc={max_anc}")
        for col, node in enumerate(unq_list):
            anc_idx[b, col] = node
        unq_set = set(unq_list)
        for i in range(s, e):
            r = i - s
            # Leaf in block = node NOT in unq (handled by scalar self-attn in fstattention)
            if i not in unq_set:
                leaf_idx[b, r] = i
            for col, node in enumerate(unq_list):
                if node in strict_anc[i] or node == i:
                    anc_mask[b, r, col] = True
    return anc_idx.to(device), anc_mask.to(device), leaf_idx.to(device)


@triton.jit
def _fst_attention_paged_kernel(
    q, kv, bt, anc_idx, anc_mask, leaf_idx, cu, start, o1, lse1, out, lse_out, scale,
    bt_stride, kv_b, kv_h, kv_n, q_t, q_h, o_t, o_h, lse_h, lo_t,
    am_b, am_q,
    HQ: tl.constexpr, HKV: tl.constexpr, D: tl.constexpr, BS: tl.constexpr,
    BQ: tl.constexpr, MAX_ANC: tl.constexpr,
    HAS_PREFIX: tl.constexpr, WRITE_LSE: tl.constexpr,
):
    """Faithful paged adaptation of austinsilveria/fstattention/fstattention.py:
    per-query-head (no GQA packing), unique ancestor gather + mask, scalar leaf self-attn."""
    r = tl.program_id(0)
    h = tl.program_id(1)
    b_idx = tl.program_id(2)
    g = h // (HQ // HKV)
    c0 = tl.load(cu + r); n = tl.load(cu + r + 1) - c0; s0 = tl.load(start + r)
    s = b_idx * BQ
    if s >= n:
        return
    offs_q = tl.arange(0, BQ)
    offs_n = tl.arange(0, MAX_ANC)
    offs_d = tl.arange(0, D)
    i = s + offs_q
    live = i < n
    t = c0 + i

    a_idx = tl.load(anc_idx + b_idx * MAX_ANC + offs_n)
    a_mask = tl.load(anc_mask + b_idx * am_b + offs_q[:, None] * am_q + offs_n[None, :])
    l_idx = tl.load(leaf_idx + b_idx * BQ + offs_q)

    qt = tl.load(q + t[:, None] * q_t + h * q_h + offs_d[None, :], mask=live[:, None], other=0.0)
    # Block ancestors
    a_ok = a_idx != -1
    a_p = s0 + tl.where(a_ok, a_idx, 0)
    a_off = tl.load(bt + r * bt_stride + a_p // BS, mask=a_ok, other=0).to(tl.int64) * kv_b + g * kv_h + (a_p % BS) * kv_n
    kt = tl.load(kv + a_off[:, None] + offs_d[None, :], mask=a_ok[:, None], other=0.0)
    sc = tl.dot(qt, tl.trans(kt)) * scale
    sc = tl.where(a_mask & live[:, None] & a_ok[None, :], sc, -float("inf"))

    # Scalar leaf self-attention
    l_ok = (l_idx != -1) & live
    l_p = s0 + tl.where(l_ok, l_idx, 0)
    l_off = tl.load(bt + r * bt_stride + l_p // BS, mask=l_ok, other=0).to(tl.int64) * kv_b + g * kv_h + (l_p % BS) * kv_n
    lk = tl.load(kv + l_off[:, None] + offs_d[None, :], mask=l_ok[:, None], other=0.0)
    lsc = tl.sum(qt.to(tl.float32) * lk.to(tl.float32), axis=1) * scale
    lsc = tl.where(l_ok, lsc, -float("inf"))

    mn = tl.maximum(tl.max(sc, axis=1), lsc)
    w = tl.where(a_mask & live[:, None] & a_ok[None, :], tl.exp(sc - mn[:, None]), 0.0)
    lw = tl.where(l_ok, tl.exp(lsc - mn), 0.0)

    vt = tl.load(kv + a_off[:, None] + D + offs_d[None, :], mask=a_ok[:, None], other=0.0)
    lv = tl.load(kv + l_off[:, None] + D + offs_d[None, :], mask=l_ok[:, None], other=0.0)
    acc = tl.dot(w.to(vt.dtype), vt) + lw[:, None] * lv.to(tl.float32)
    l = tl.sum(w, axis=1) + lw
    inv_l = 1.0 / tl.where(live, l, 1.0)
    if HAS_PREFIX:
        l1 = tl.load(lse1 + h * lse_h + t, mask=live, other=0.0)
        x1 = tl.load(o1 + t[:, None] * o_t + h * o_h + offs_d[None, :], mask=live[:, None], other=0.0).to(tl.float32)
        l2 = mn + tl.log(tl.where(live, l, 1.0)); mx = tl.maximum(l1, l2)
        a1 = tl.exp(l1 - mx); a2 = tl.exp(l2 - mx)
        res = (x1 * a1[:, None] + acc * inv_l[:, None] * a2[:, None]) / (a1 + a2)[:, None]
        tl.store(out + t[:, None] * o_t + h * o_h + offs_d[None, :], res.to(out.dtype.element_ty), mask=live[:, None])
        if WRITE_LSE:
            tl.store(lse_out + h * lo_t + t, mx + tl.log(a1 + a2), mask=live)
    else:
        tl.store(out + t[:, None] * o_t + h * o_h + offs_d[None, :], (acc * inv_l[:, None]).to(out.dtype.element_ty), mask=live[:, None])
        if WRITE_LSE:
            tl.store(lse_out + h * lo_t + t, mn + tl.log(tl.where(live, l, 1.0)), mask=live)


def fstattention_control(
    q, kv_cache, block_table, anc_idx, anc_mask, leaf_idx, cu, start, out, scale, most,
    *, o1=None, lse1=None, lse_out=None, bq=16, num_warps=4,
):
    T, H, D = q.shape; _, KVH, BS, _ = kv_cache.shape
    has_prefix = o1 is not None and lse1 is not None
    write_lse = lse_out is not None
    _fst_attention_paged_kernel[(cu.shape[0] - 1, H, math.ceil(most / bq))](
        q, kv_cache, block_table, anc_idx, anc_mask, leaf_idx, cu, start,
        o1 if has_prefix else out, lse1 if has_prefix else anc_idx,
        out, lse_out if write_lse else anc_idx, scale,
        block_table.stride(0), kv_cache.stride(0), kv_cache.stride(1), kv_cache.stride(2),
        q.stride(0), q.stride(1), out.stride(0), out.stride(1),
        lse1.stride(0) if has_prefix else 0, lse_out.stride(0) if write_lse else 0,
        anc_mask.stride(0), anc_mask.stride(1),
        HQ=H, HKV=KVH, D=D, BS=BS, BQ=bq, MAX_ANC=anc_idx.shape[1],
        HAS_PREFIX=has_prefix, WRITE_LSE=write_lse, num_warps=num_warps,
    )
    return out


# ---------------------------------------------------------------------------
# 7. Fused Triton Prefix Attention returning natural-log LSE (fair D=32 control)
# ---------------------------------------------------------------------------

@triton.jit
def _triton_prefix_lse_kernel(
    q, k_pref, v_pref, cu, start, o1, lse1, scale,
    q_t, q_h, kp_b, kp_h, kp_s, vp_b, vp_h, vp_s, o_t, o_h, lse_h,
    GQ: tl.constexpr, GS: tl.constexpr, NS: tl.constexpr, D: tl.constexpr,
    BQ: tl.constexpr, BK: tl.constexpr,
    HAS_PARTIAL_D: tl.constexpr = False, D_TILE: tl.constexpr = 0,
):
    r = tl.program_id(0)
    gs = tl.program_id(1)
    g = gs // NS
    sub = gs % NS
    b_idx = tl.program_id(2)
    c0 = tl.load(cu + r)
    n = tl.load(cu + r + 1) - c0
    s0 = tl.load(start + r)
    s = b_idx * BQ
    if s >= n:
        return
    R: tl.constexpr = BQ * GS
    row = tl.arange(0, R)
    qi = s + row // GS
    jh = sub * GS + (row % GS)
    h = g * GQ + jh
    live = (qi < n) & (jh < GQ)
    t = c0 + qi
    DT: tl.constexpr = D_TILE if HAS_PARTIAL_D else D
    d = tl.arange(0, DT)
    qt = tl.load(q + t[:, None] * q_t + h[:, None] * q_h + d[None, :], mask=live[:, None], other=0.0)
    if HAS_PARTIAL_D:
        qt1 = tl.load(q + t[:, None] * q_t + h[:, None] * q_h + DT + d[None, :], mask=live[:, None], other=0.0)
    m = tl.full((R,), -1e30, tl.float32)
    l = tl.zeros((R,), tl.float32)
    acc = tl.zeros((R, DT), tl.float32)
    if HAS_PARTIAL_D:
        acc1 = tl.zeros((R, DT), tl.float32)
    for k0 in range(0, s0, BK):
        p = k0 + tl.arange(0, BK)
        ok = p < s0
        kt = tl.load(k_pref + r * kp_b + g * kp_h + p[:, None] * kp_s + d[None, :], mask=ok[:, None], other=0.0)
        sc = tl.dot(qt, tl.trans(kt))
        if HAS_PARTIAL_D:
            kt1 = tl.load(k_pref + r * kp_b + g * kp_h + p[:, None] * kp_s + DT + d[None, :], mask=ok[:, None], other=0.0)
            sc = sc + tl.dot(qt1, tl.trans(kt1))
        sc = sc * scale
        sc = tl.where(live[:, None] & ok[None, :], sc, -float("inf"))
        mn = tl.maximum(m, tl.max(sc, 1))
        a = tl.exp(m - mn)
        w = tl.where(live[:, None] & ok[None, :], tl.exp(sc - mn[:, None]), 0.0)
        vt = tl.load(v_pref + r * vp_b + g * vp_h + p[:, None] * vp_s + d[None, :], mask=ok[:, None], other=0.0)
        acc = acc * a[:, None] + tl.dot(w.to(vt.dtype), vt)
        if HAS_PARTIAL_D:
            vt1 = tl.load(v_pref + r * vp_b + g * vp_h + p[:, None] * vp_s + DT + d[None, :], mask=ok[:, None], other=0.0)
            acc1 = acc1 * a[:, None] + tl.dot(w.to(vt1.dtype), vt1)
        l = l * a + tl.sum(w, 1)
        m = mn
    inv_l = 1.0 / tl.where(live, l, 1.0)
    tl.store(o1 + t[:, None] * o_t + h[:, None] * o_h + d[None, :], (acc * inv_l[:, None]).to(o1.dtype.element_ty), mask=live[:, None])
    if HAS_PARTIAL_D:
        tl.store(o1 + t[:, None] * o_t + h[:, None] * o_h + DT + d[None, :], (acc1 * inv_l[:, None]).to(o1.dtype.element_ty), mask=live[:, None])
    tl.store(lse1 + h * lse_h + t, m + tl.log(tl.where(live, l, 1.0)), mask=live)


def triton_prefix_lse(
    q: torch.Tensor,
    k_pref: torch.Tensor,
    v_pref: torch.Tensor,
    cu: torch.Tensor,
    start: torch.Tensor,
    o1: torch.Tensor,
    lse1: torch.Tensor,
    scale: float,
    most: int,
    *,
    bq: int = 16,
    bk: int = 32,
    max_gs: int = 4,
    num_warps: int = 4,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fused Flash-style dense prefix kernel over [0, P) returning (o1, natural_lse1)."""
    T, H, D = q.shape
    B, HKV, _, _ = k_pref.shape
    has_partial_d = D == 512
    d_tile = 256 if has_partial_d else D
    GQ = H // HKV
    GS = min(triton.next_power_of_2(GQ), max_gs)
    NS = math.ceil(GQ / GS)
    _triton_prefix_lse_kernel[(B, HKV * NS, math.ceil(most / bq))](
        q, k_pref, v_pref, cu, start, o1, lse1, scale,
        q.stride(0), q.stride(1),
        k_pref.stride(0), k_pref.stride(1), k_pref.stride(2),
        v_pref.stride(0), v_pref.stride(1), v_pref.stride(2),
        o1.stride(0), o1.stride(1), lse1.stride(0),
        GQ=GQ, GS=GS, NS=NS, D=D, BQ=bq, BK=bk,
        HAS_PARTIAL_D=has_partial_d, D_TILE=d_tile, num_warps=num_warps,
        num_stages=1 if has_partial_d else 2,
    )
    return o1, lse1


# ---------------------------------------------------------------------------
# 8. Optimized Spancast Sliding-Window Controls (Adversarial Audit)
# ---------------------------------------------------------------------------

@triton.jit
def _spancast_tree_window_opt_depth_kernel(
    q, kv, bt, masks, depths, cu, start, out, scale, window,
    bt_stride, kv_b, kv_h, kv_n, q_t, q_h, o_t, o_h,
    GQ: tl.constexpr, GS: tl.constexpr, NS: tl.constexpr, D: tl.constexpr,
    BS: tl.constexpr, BQ: tl.constexpr, BK: tl.constexpr, NB: tl.constexpr, NW: tl.constexpr,
    EARLY_STOP: tl.constexpr,
):
    """Exact Spancast `_tree_window`, except `depth` is loaded in O(1) instead of
    the unrolled NW*32 bit-by-bit popcount loop. EARLY_STOP=True additionally
    stops the tree key loop at `min(b*BQ + BQ, n)` (isolating DFS early stop)."""
    r = tl.program_id(0); gs = tl.program_id(1); g = gs // NS; sub = gs % NS; b = tl.program_id(2)
    c0 = tl.load(cu + r); n = tl.load(cu + r + 1) - c0; s0 = tl.load(start + r)
    s = b * BQ
    if s >= n:
        return
    R: tl.constexpr = BQ * GS; row = tl.arange(0, R)
    i = s + row // GS; jh = sub * GS + (row % GS); h = g * GQ + jh
    live = (i < n) & (jh < GQ); t = c0 + i; qa = s0 + i
    d = tl.arange(0, D)
    qt = tl.load(q + t[:, None] * q_t + h[:, None] * q_h + d[None, :], mask=live[:, None], other=0.0)
    d_row = tl.load(depths + t, mask=live, other=0)
    lb = tl.maximum(s0 + d_row + 1 - window, 0)
    lo = tl.min(tl.where(live, lb, s0)) // BK * BK
    m = tl.full((R,), -1e30, tl.float32); l = tl.zeros((R,), tl.float32); acc = tl.zeros((R, D), tl.float32)
    for k0 in range(lo, s0, BK):
        p = k0 + tl.arange(0, BK); ok = p < s0
        off = tl.load(bt + r * bt_stride + p // BS, mask=ok, other=0).to(tl.int64) * kv_b + g * kv_h + (p % BS) * kv_n
        kt = tl.load(kv + off[:, None] + d[None, :], mask=ok[:, None], other=0.0)
        sc = tl.dot(qt, tl.trans(kt)) * scale
        vis = ok[None, :] & (p[None, :] >= lb[:, None]) & live[:, None]
        sc = tl.where(vis, sc, -float("inf")); mn = tl.maximum(m, tl.max(sc, 1)); a = tl.exp(m - mn)
        wgt = tl.where(vis, tl.exp(sc - mn[:, None]), 0.0)
        vt = tl.load(kv + off[:, None] + D + d[None, :], mask=ok[:, None], other=0.0)
        acc = acc * a[:, None] + tl.dot(wgt.to(vt.dtype), vt); l = l * a + tl.sum(wgt, 1); m = mn
    k_end = tl.minimum(s + BQ, n) if EARLY_STOP else NB
    for k0 in range(0, k_end, BK):
        j = k0 + tl.arange(0, BK); p = s0 + j; ok = j < n
        off = tl.load(bt + r * bt_stride + p // BS, mask=ok, other=0).to(tl.int64) * kv_b + g * kv_h + (p % BS) * kv_n
        kt = tl.load(kv + off[:, None] + d[None, :], mask=ok[:, None], other=0.0)
        sc = tl.dot(qt, tl.trans(kt)) * scale
        wd = tl.load(masks + t * NW + k0 // BK, mask=live, other=0)
        vis = ok[None, :] & (p[None, :] <= qa[:, None]) & (((wd[:, None] >> (j % BK)[None, :]) & 1) != 0)
        sc = tl.where(vis, sc, -float("inf")); mn = tl.maximum(m, tl.max(sc, 1)); a = tl.exp(m - mn)
        wgt = tl.where(vis, tl.exp(sc - mn[:, None]), 0.0)
        vt = tl.load(kv + off[:, None] + D + d[None, :], mask=ok[:, None], other=0.0)
        acc = acc * a[:, None] + tl.dot(wgt.to(vt.dtype), vt); l = l * a + tl.sum(wgt, 1); m = mn
    res = acc / tl.where(live, l, 1.0)[:, None]
    tl.store(out + t[:, None] * o_t + h[:, None] * o_h + d[None, :], res.to(out.dtype.element_ty), mask=live[:, None])


def spancast_tree_window_opt_depth(
    q, kv_cache, block_table, masks, depths, cu, start, out, scale, most, window,
    *, early_stop: bool = False, bq=16, bk=32, max_gs=4, num_warps=4,
):
    T, H, D = q.shape; _, KVH, BS, _ = kv_cache.shape
    NB = math.ceil(most / bk) * bk
    GQ = H // KVH; GS = min(triton.next_power_of_2(GQ), max_gs); NS = math.ceil(GQ / GS)
    _spancast_tree_window_opt_depth_kernel[(cu.shape[0] - 1, KVH * NS, math.ceil(most / bq))](
        q, kv_cache, block_table, masks, depths, cu, start, out, scale, window,
        block_table.stride(0), kv_cache.stride(0), kv_cache.stride(1), kv_cache.stride(2),
        q.stride(0), q.stride(1), out.stride(0), out.stride(1),
        GQ=GQ, GS=GS, NS=NS, D=D, BS=BS, BQ=bq, BK=bk, NB=NB, NW=masks.shape[1],
        EARLY_STOP=early_stop, num_warps=num_warps,
    )
    return out


# ---------------------------------------------------------------------------
# 9. Single-Kernel Fused Prefix + Grouped Walk (Strongest Zero-DFS Control)
# ---------------------------------------------------------------------------

@triton.jit
def _grouped_walk_fused_prefix_kernel(
    q, kv, bt, parents, cu, start, out, scale,
    bt_stride, kv_b, kv_h, kv_n, q_t, q_h, o_t, o_h,
    HQ: tl.constexpr, HKV: tl.constexpr, D: tl.constexpr, BS: tl.constexpr,
    BQ: tl.constexpr, GH: tl.constexpr, BK_PREF: tl.constexpr, MAX_DEPTH: tl.constexpr,
):
    """Single-kernel fused prefix (BK_PREF tensor-core loop) + parent-pointer walk.
    Zero prefix split, zero o1/lse1 traffic, zero merge, zero anc_table, zero DFS order."""
    r = tl.program_id(0)
    hg = tl.program_id(1)
    b_idx = tl.program_id(2)
    c0 = tl.load(cu + r); n = tl.load(cu + r + 1) - c0; s0 = tl.load(start + r)
    s = b_idx * BQ
    if s >= n:
        return
    R: tl.constexpr = BQ * GH
    row = tl.arange(0, R)
    qi_local = row // GH
    jh = row % GH
    head_base = hg * GH
    h = head_base + jh
    kv_head = head_base // (HQ // HKV)
    loc = s + qi_local
    valid = loc < n
    t = c0 + loc
    d = tl.arange(0, D)

    qt_2d = tl.load(q + t[:, None] * q_t + h[:, None] * q_h + d[None, :], mask=valid[:, None], other=0.0)
    m = tl.full((R,), -1e30, tl.float32)
    l = tl.zeros((R,), tl.float32)
    acc = tl.zeros((R, D), tl.float32)

    # 1. Dense prefix loop [0, s0) using tensor cores
    for k0 in range(0, s0, BK_PREF):
        p = k0 + tl.arange(0, BK_PREF)
        ok = p < s0
        off = tl.load(bt + r * bt_stride + p // BS, mask=ok, other=0).to(tl.int64) * kv_b + kv_head * kv_h + (p % BS) * kv_n
        kt = tl.load(kv + off[:, None] + d[None, :], mask=ok[:, None], other=0.0)
        sc = tl.dot(qt_2d, tl.trans(kt)) * scale
        vis = valid[:, None] & ok[None, :]
        sc = tl.where(vis, sc, -float("inf"))
        mn = tl.maximum(m, tl.max(sc, 1))
        a = tl.exp(m - mn)
        w = tl.where(vis, tl.exp(sc - mn[:, None]), 0.0)
        vt = tl.load(kv + off[:, None] + D + d[None, :], mask=ok[:, None], other=0.0)
        acc = acc * a[:, None] + tl.dot(w.to(vt.dtype), vt)
        l = l * a + tl.sum(w, 1)
        m = mn

    # 2. Parent-pointer walk over tree ancestors (per query token, shared KV head)
    q_loc = s + tl.arange(0, BQ)
    q_valid = q_loc < n
    cur_q = q_loc.to(tl.int32)
    prev_q = tl.full((BQ,), -1, tl.int32)
    active_q = q_valid
    qt_3d = tl.reshape(qt_2d, (BQ, GH, D)).to(tl.float32)
    m_3d = tl.reshape(m, (BQ, GH))
    l_3d = tl.reshape(l, (BQ, GH))
    acc_3d = tl.reshape(acc, (BQ, GH, D))
    step = 0
    while (step < MAX_DEPTH + 1) & (tl.sum(active_q.to(tl.int32), 0) > 0):
        pw = s0 + cur_q
        offw = tl.load(bt + r * bt_stride + pw // BS, mask=active_q, other=0).to(tl.int64) * kv_b + kv_head * kv_h + (pw % BS) * kv_n
        ktw = tl.load(kv + offw[:, None] + d[None, :], mask=active_q[:, None], other=0.0).to(tl.float32)
        vtw = tl.load(kv + offw[:, None] + D + d[None, :], mask=active_q[:, None], other=0.0).to(tl.float32)
        scw = tl.sum(qt_3d * ktw[:, None, :], axis=2) * scale
        scw = tl.where(active_q[:, None], scw, -float("inf"))
        mnw = tl.maximum(m_3d, scw)
        aw = tl.where(q_valid[:, None], tl.exp(m_3d - mnw), 0.0)
        ww = tl.where(active_q[:, None], tl.exp(scw - mnw), 0.0)
        l_3d = l_3d * aw + ww
        acc_3d = acc_3d * aw[:, :, None] + ww[:, :, None] * vtw[:, None, :]
        m_3d = mnw
        prev_q = cur_q
        cur_q = tl.load(parents + c0 + cur_q, mask=active_q, other=0)
        active_q = q_valid & (cur_q != prev_q)
        step += 1

    res_3d = acc_3d / tl.where(q_valid[:, None, None], l_3d[:, :, None], 1.0)
    res_2d = tl.reshape(res_3d, (R, D))
    tl.store(out + t[:, None] * o_t + h[:, None] * o_h + d[None, :], res_2d.to(out.dtype.element_ty), mask=valid[:, None])


def grouped_walk_fused_prefix(
    q, kv_cache, block_table, parents, cu, start, out, scale, most, max_depth,
    *, bq=16, gh=None, bk_pref=32, num_warps=4,
):
    T, H, D = q.shape; _, KVH, BS, _ = kv_cache.shape
    gq = H // KVH
    if gh is None:
        gh = min(triton.next_power_of_2(gq), 4)
    assert gh <= gq, f"grouped_walk_fused_prefix requires gh ({gh}) <= gq ({gq})"
    assert bq * gh >= 16
    _grouped_walk_fused_prefix_kernel[(cu.shape[0] - 1, H // gh, math.ceil(most / bq))](
        q, kv_cache, block_table, parents, cu, start, out, scale,
        block_table.stride(0), kv_cache.stride(0), kv_cache.stride(1), kv_cache.stride(2),
        q.stride(0), q.stride(1), out.stride(0), out.stride(1),
        HQ=H, HKV=KVH, D=D, BS=BS, BQ=bq, GH=gh, BK_PREF=bk_pref, MAX_DEPTH=max_depth, num_warps=num_warps,
    )
    return out


# ---------------------------------------------------------------------------
# 10. Zero-Scatter Contiguous Fused Prefix + Grouped Walk (vs single_tile_contig)
# ---------------------------------------------------------------------------

@triton.jit
def _grouped_walk_fused_prefix_contig_kernel(
    q, k_pref, v_pref, k_tree, v_tree, parents, cu, start, out, scale,
    kp_b, kp_h, kp_s, vp_b, vp_h, vp_s,
    kt_t, kt_h, vt_t, vt_h, q_t, q_h, o_t, o_h,
    HQ: tl.constexpr, HKV: tl.constexpr, D: tl.constexpr,
    BQ: tl.constexpr, GH: tl.constexpr, BK_PREF: tl.constexpr, MAX_DEPTH: tl.constexpr,
):
    """Exact zero-scatter contiguous twin of `_grouped_walk_fused_prefix_kernel`.
    Reads directly from contiguous prefix [B, HKV, P, D] and live tree [T, HKV, D]."""
    r = tl.program_id(0)
    hg = tl.program_id(1)
    b_idx = tl.program_id(2)
    c0 = tl.load(cu + r); n = tl.load(cu + r + 1) - c0; s0 = tl.load(start + r)
    s = b_idx * BQ
    if s >= n:
        return
    R: tl.constexpr = BQ * GH
    row = tl.arange(0, R)
    qi_local = row // GH
    jh = row % GH
    head_base = hg * GH
    h = head_base + jh
    kv_head = head_base // (HQ // HKV)
    loc = s + qi_local
    valid = loc < n
    t = c0 + loc
    d = tl.arange(0, D)

    qt_2d = tl.load(q + t[:, None] * q_t + h[:, None] * q_h + d[None, :], mask=valid[:, None], other=0.0)
    m = tl.full((R,), -1e30, tl.float32)
    l = tl.zeros((R,), tl.float32)
    acc = tl.zeros((R, D), tl.float32)

    for k0 in range(0, s0, BK_PREF):
        p = k0 + tl.arange(0, BK_PREF)
        ok = p < s0
        kt = tl.load(k_pref + r * kp_b + kv_head * kp_h + p[:, None] * kp_s + d[None, :], mask=ok[:, None], other=0.0)
        sc = tl.dot(qt_2d, tl.trans(kt)) * scale
        vis = valid[:, None] & ok[None, :]
        sc = tl.where(vis, sc, -float("inf"))
        mn = tl.maximum(m, tl.max(sc, 1))
        a = tl.exp(m - mn)
        w = tl.where(vis, tl.exp(sc - mn[:, None]), 0.0)
        vt = tl.load(v_pref + r * vp_b + kv_head * vp_h + p[:, None] * vp_s + d[None, :], mask=ok[:, None], other=0.0)
        acc = acc * a[:, None] + tl.dot(w.to(vt.dtype), vt)
        l = l * a + tl.sum(w, 1)
        m = mn

    q_loc = s + tl.arange(0, BQ)
    q_valid = q_loc < n
    cur_q = q_loc.to(tl.int32)
    prev_q = tl.full((BQ,), -1, tl.int32)
    active_q = q_valid
    qt_3d = tl.reshape(qt_2d, (BQ, GH, D)).to(tl.float32)
    m_3d = tl.reshape(m, (BQ, GH))
    l_3d = tl.reshape(l, (BQ, GH))
    acc_3d = tl.reshape(acc, (BQ, GH, D))
    step = 0
    while (step < MAX_DEPTH + 1) & (tl.sum(active_q.to(tl.int32), 0) > 0):
        tp = c0 + cur_q
        ktw = tl.load(k_tree + tp[:, None] * kt_t + kv_head * kt_h + d[None, :], mask=active_q[:, None], other=0.0).to(tl.float32)
        vtw = tl.load(v_tree + tp[:, None] * vt_t + kv_head * vt_h + d[None, :], mask=active_q[:, None], other=0.0).to(tl.float32)
        scw = tl.sum(qt_3d * ktw[:, None, :], axis=2) * scale
        scw = tl.where(active_q[:, None], scw, -float("inf"))
        mnw = tl.maximum(m_3d, scw)
        aw = tl.where(q_valid[:, None], tl.exp(m_3d - mnw), 0.0)
        ww = tl.where(active_q[:, None], tl.exp(scw - mnw), 0.0)
        l_3d = l_3d * aw + ww
        acc_3d = acc_3d * aw[:, :, None] + ww[:, :, None] * vtw[:, None, :]
        m_3d = mnw
        prev_q = cur_q
        cur_q = tl.load(parents + tp, mask=active_q, other=0)
        active_q = q_valid & (cur_q != prev_q)
        step += 1

    res_3d = acc_3d / tl.where(q_valid[:, None, None], l_3d[:, :, None], 1.0)
    res_2d = tl.reshape(res_3d, (R, D))
    tl.store(out + t[:, None] * o_t + h[:, None] * o_h + d[None, :], res_2d.to(out.dtype.element_ty), mask=valid[:, None])


def grouped_walk_fused_prefix_contig(
    q: torch.Tensor,
    k_pref: torch.Tensor,
    v_pref: torch.Tensor,
    k_tree: torch.Tensor,
    v_tree: torch.Tensor,
    parents: torch.Tensor,
    cu: torch.Tensor,
    start: torch.Tensor,
    out: torch.Tensor,
    scale: float,
    most: int,
    max_depth: int,
    *,
    bq: int = 16,
    gh: int | None = None,
    bk_pref: int = 128,
    num_warps: int = 4,
) -> torch.Tensor:
    T, H, D = q.shape
    B, HKV, _, _ = k_pref.shape
    gq = H // HKV
    if gh is None:
        gh = min(triton.next_power_of_2(gq), 4)
    assert gh <= gq, f"grouped_walk_fused_prefix_contig requires gh ({gh}) <= gq ({gq})"
    assert bq * gh >= 16
    _grouped_walk_fused_prefix_contig_kernel[(B, H // gh, math.ceil(most / bq))](
        q, k_pref, v_pref, k_tree, v_tree, parents, cu, start, out, scale,
        k_pref.stride(0), k_pref.stride(1), k_pref.stride(2),
        v_pref.stride(0), v_pref.stride(1), v_pref.stride(2),
        k_tree.stride(0), k_tree.stride(1), v_tree.stride(0), v_tree.stride(1),
        q.stride(0), q.stride(1), out.stride(0), out.stride(1),
        HQ=H, HKV=HKV, D=D, BQ=bq, GH=gh, BK_PREF=bk_pref, MAX_DEPTH=max_depth, num_warps=num_warps,
        num_stages=1 if (D >= 128 and bk_pref >= 128) else 2,
    )
    return out


# ---------------------------------------------------------------------------
# 11. Fast Fused Beam Attention (Shared Prefix + Per-Beam Suffix, Zero Copy!)
# ---------------------------------------------------------------------------

@triton.jit
def _beam_fused_attention_contig_kernel(
    q, k_pref, v_pref, k_beam, v_beam, out, scale, pref_len, beam_len,
    q_b, q_w, q_h,
    kp_b, kp_h, kp_s, vp_b, vp_h, vp_s,
    kb_b, kb_w, kb_h, kb_s, vb_b, vb_w, vb_h, vb_s,
    o_b, o_w, o_h,
    W: tl.constexpr, HQ: tl.constexpr, HKV: tl.constexpr, D: tl.constexpr,
    BW: tl.constexpr, BK_PREF: tl.constexpr, BK_BEAM: tl.constexpr,
):
    """Fused attention for constrained beam search over shared user prefix [B, HKV, P, D]
    plus per-beam generated suffix [B, W, HKV, beam_len, D] without duplicating prefix KV."""
    r = tl.program_id(0)
    h = tl.program_id(1)
    wb = tl.program_id(2)
    kv_h = h // (HQ // HKV)
    w_offs = wb * BW + tl.arange(0, BW)
    w_ok = w_offs < W
    d = tl.arange(0, D)

    qt = tl.load(q + r * q_b + w_offs[:, None] * q_w + h * q_h + d[None, :], mask=w_ok[:, None], other=0.0)
    m = tl.full((BW,), -1e30, tl.float32)
    l = tl.zeros((BW,), tl.float32)
    acc = tl.zeros((BW, D), tl.float32)

    # 1. Shared user prefix [0, pref_len) — loaded ONCE per (r, kv_h, wb)!
    for k0 in range(0, pref_len, BK_PREF):
        p = k0 + tl.arange(0, BK_PREF)
        ok = p < pref_len
        kt = tl.load(k_pref + r * kp_b + kv_h * kp_h + p[:, None] * kp_s + d[None, :], mask=ok[:, None], other=0.0)
        sc = tl.dot(qt, tl.trans(kt)) * scale
        vis = w_ok[:, None] & ok[None, :]
        sc = tl.where(vis, sc, -float("inf"))
        mn = tl.maximum(m, tl.max(sc, 1))
        a = tl.exp(m - mn)
        wgt = tl.where(vis, tl.exp(sc - mn[:, None]), 0.0)
        vt = tl.load(v_pref + r * vp_b + kv_h * vp_h + p[:, None] * vp_s + d[None, :], mask=ok[:, None], other=0.0)
        acc = acc * a[:, None] + tl.dot(wgt.to(vt.dtype), vt)
        l = l * a + tl.sum(wgt, 1)
        m = mn

    # 2. Per-beam generated suffix [0, beam_len) — exact scalar dot per beam step (beam_len <= 4!)
    qt_f = qt.to(tl.float32)
    for s in range(0, beam_len):
        kb = tl.load(
            k_beam + r * kb_b + w_offs[:, None] * kb_w + kv_h * kb_h + s * kb_s + d[None, :],
            mask=w_ok[:, None], other=0.0,
        ).to(tl.float32)
        sc_s = tl.sum(qt_f * kb, axis=1) * scale
        sc_s = tl.where(w_ok, sc_s, -float("inf"))
        mn_s = tl.maximum(m, sc_s)
        a_s = tl.where(w_ok, tl.exp(m - mn_s), 0.0)
        w_s = tl.where(w_ok, tl.exp(sc_s - mn_s), 0.0)
        vb = tl.load(
            v_beam + r * vb_b + w_offs[:, None] * vb_w + kv_h * vb_h + s * vb_s + d[None, :],
            mask=w_ok[:, None], other=0.0,
        ).to(tl.float32)
        acc = acc * a_s[:, None] + w_s[:, None] * vb
        l = l * a_s + w_s
        m = mn_s

    res = acc / tl.where(w_ok, l, 1.0)[:, None]
    tl.store(out + r * o_b + w_offs[:, None] * o_w + h * o_h + d[None, :], res.to(out.dtype.element_ty), mask=w_ok[:, None])


def beam_fused_attention_contig(
    q: torch.Tensor,
    k_pref: torch.Tensor,
    v_pref: torch.Tensor,
    k_beam: torch.Tensor,
    v_beam: torch.Tensor,
    out: torch.Tensor,
    scale: float,
    *,
    bw: int = 16,
    bk_pref: int = 128,
    num_warps: int = 4,
) -> torch.Tensor:
    """q: [B, W, HQ, D], k_pref/v_pref: [B, HKV, P, D], k_beam/v_beam: [B, W, HKV, beam_len, D]."""
    B, W, HQ, D = q.shape
    _, HKV, P, _ = k_pref.shape
    beam_len = k_beam.shape[3]
    _beam_fused_attention_contig_kernel[(B, HQ, math.ceil(W / bw))](
        q, k_pref, v_pref, k_beam, v_beam, out, scale, P, beam_len,
        q.stride(0), q.stride(1), q.stride(2),
        k_pref.stride(0), k_pref.stride(1), k_pref.stride(2),
        v_pref.stride(0), v_pref.stride(1), v_pref.stride(2),
        k_beam.stride(0), k_beam.stride(1), k_beam.stride(2), k_beam.stride(3),
        v_beam.stride(0), v_beam.stride(1), v_beam.stride(2), v_beam.stride(3),
        out.stride(0), out.stride(1), out.stride(2),
        W=W, HQ=HQ, HKV=HKV, D=D, BW=bw, BK_PREF=bk_pref, BK_BEAM=max(1, beam_len),
        num_warps=num_warps,
    )
    return out


# ---------------------------------------------------------------------------
# 12. Grouped Walk Sliding-Window Kernel (Gemma 4 E2B D=256 symmetry)
# ---------------------------------------------------------------------------

@triton.jit
def _grouped_walk_tree_window_kernel(
    q, kv, bt, parents, depths, cu, start, out, scale, window,
    bt_stride, kv_b, kv_h, kv_n, q_t, q_h, o_t, o_h,
    HQ: tl.constexpr, HKV: tl.constexpr, D: tl.constexpr, BS: tl.constexpr,
    BQ: tl.constexpr, GH: tl.constexpr, BK_PREF: tl.constexpr, MAX_DEPTH: tl.constexpr,
):
    """Exact sliding-window tree attention using O(1) depths for prefix lower bound
    + parent-pointer walk over tree ancestors (no DFS compaction, no anc_table)."""
    r = tl.program_id(0)
    hg = tl.program_id(1)
    b_idx = tl.program_id(2)
    c0 = tl.load(cu + r); n = tl.load(cu + r + 1) - c0; s0 = tl.load(start + r)
    s = b_idx * BQ
    if s >= n:
        return
    R: tl.constexpr = BQ * GH
    row = tl.arange(0, R)
    qi_local = row // GH
    jh = row % GH
    head_base = hg * GH
    h = head_base + jh
    kv_head = head_base // (HQ // HKV)
    loc = s + qi_local
    valid = loc < n
    t = c0 + loc
    d = tl.arange(0, D)

    d_row = tl.load(depths + t, mask=valid, other=0)
    lb = tl.maximum(s0 + d_row + 1 - window, 0)
    lo = tl.min(tl.where(valid, lb, s0)) // BK_PREF * BK_PREF

    qt_2d = tl.load(q + t[:, None] * q_t + h[:, None] * q_h + d[None, :], mask=valid[:, None], other=0.0)
    m = tl.full((R,), -1e30, tl.float32)
    l = tl.zeros((R,), tl.float32)
    acc = tl.zeros((R, D), tl.float32)

    # 1. Sliding prefix window [lo, s0)
    for k0 in range(lo, s0, BK_PREF):
        p = k0 + tl.arange(0, BK_PREF)
        ok = p < s0
        off = tl.load(bt + r * bt_stride + p // BS, mask=ok, other=0).to(tl.int64) * kv_b + kv_head * kv_h + (p % BS) * kv_n
        kt = tl.load(kv + off[:, None] + d[None, :], mask=ok[:, None], other=0.0)
        sc = tl.dot(qt_2d, tl.trans(kt)) * scale
        vis = valid[:, None] & ok[None, :] & (p[None, :] >= lb[:, None])
        sc = tl.where(vis, sc, -float("inf"))
        mn = tl.maximum(m, tl.max(sc, 1))
        a = tl.exp(m - mn)
        w = tl.where(vis, tl.exp(sc - mn[:, None]), 0.0)
        vt = tl.load(kv + off[:, None] + D + d[None, :], mask=ok[:, None], other=0.0)
        acc = acc * a[:, None] + tl.dot(w.to(vt.dtype), vt)
        l = l * a + tl.sum(w, 1)
        m = mn

    # 2. Parent-pointer walk over tree ancestors respecting sliding window
    q_loc = s + tl.arange(0, BQ)
    q_valid = q_loc < n
    d_q = tl.load(depths + c0 + q_loc, mask=q_valid, other=0)
    cur_q = q_loc.to(tl.int32)
    prev_q = tl.full((BQ,), -1, tl.int32)
    active_q = q_valid
    qt_3d = tl.reshape(qt_2d, (BQ, GH, D)).to(tl.float32)
    m_3d = tl.reshape(m, (BQ, GH))
    l_3d = tl.reshape(l, (BQ, GH))
    acc_3d = tl.reshape(acc, (BQ, GH, D))
    step = 0
    while (step < MAX_DEPTH + 1) & (step < window) & (tl.sum(active_q.to(tl.int32), 0) > 0):
        pw = s0 + cur_q
        offw = tl.load(bt + r * bt_stride + pw // BS, mask=active_q, other=0).to(tl.int64) * kv_b + kv_head * kv_h + (pw % BS) * kv_n
        ktw = tl.load(kv + offw[:, None] + d[None, :], mask=active_q[:, None], other=0.0).to(tl.float32)
        vtw = tl.load(kv + offw[:, None] + D + d[None, :], mask=active_q[:, None], other=0.0).to(tl.float32)
        scw = tl.sum(qt_3d * ktw[:, None, :], axis=2) * scale
        scw = tl.where(active_q[:, None], scw, -float("inf"))
        mnw = tl.maximum(m_3d, scw)
        aw = tl.where(q_valid[:, None], tl.exp(m_3d - mnw), 0.0)
        ww = tl.where(active_q[:, None], tl.exp(scw - mnw), 0.0)
        l_3d = l_3d * aw + ww
        acc_3d = acc_3d * aw[:, :, None] + ww[:, :, None] * vtw[:, None, :]
        m_3d = mnw
        prev_q = cur_q
        cur_q = tl.load(parents + c0 + cur_q, mask=active_q, other=0)
        active_q = q_valid & (cur_q != prev_q) & ((step + 1) < window)
        step += 1

    res_3d = acc_3d / tl.where(q_valid[:, None, None], l_3d[:, :, None], 1.0)
    res_2d = tl.reshape(res_3d, (R, D))
    tl.store(out + t[:, None] * o_t + h[:, None] * o_h + d[None, :], res_2d.to(out.dtype.element_ty), mask=valid[:, None])


def grouped_walk_tree_window(
    q: torch.Tensor,
    kv_cache: torch.Tensor,
    block_table: torch.Tensor,
    parents: torch.Tensor,
    depths: torch.Tensor,
    cu: torch.Tensor,
    start: torch.Tensor,
    out: torch.Tensor,
    scale: float,
    most: int,
    window: int,
    max_depth: int,
    *,
    bq: int = 16,
    gh: int | None = None,
    bk_pref: int = 32,
    num_warps: int = 4,
) -> torch.Tensor:
    T, H, D = q.shape
    _, KVH, BS, _ = kv_cache.shape
    gq = H // KVH
    if gh is None:
        gh = min(triton.next_power_of_2(gq), 4)
    assert gh <= gq, f"grouped_walk_tree_window requires gh ({gh}) <= gq ({gq})"
    assert bq * gh >= 16
    _grouped_walk_tree_window_kernel[(cu.shape[0] - 1, H // gh, math.ceil(most / bq))](
        q, kv_cache, block_table, parents, depths, cu, start, out, scale, window,
        block_table.stride(0), kv_cache.stride(0), kv_cache.stride(1), kv_cache.stride(2),
        q.stride(0), q.stride(1), out.stride(0), out.stride(1),
        HQ=H, HKV=KVH, D=D, BS=BS, BQ=bq, GH=gh, BK_PREF=bk_pref, MAX_DEPTH=max_depth, num_warps=num_warps,
    )
    return out
