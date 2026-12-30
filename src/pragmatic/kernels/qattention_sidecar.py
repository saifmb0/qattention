"""Faithful D=32 port of original MLSys QAttention + matched compaction/fusion/layout controls.

Distinct from `dfs_compact_single_tile_contig`:
  - `orig_qattn_split_contig` implements the original MLSys `_head_union` bitmap mechanism
    (explicit sorted ancestor-key union `KEYS/BITS/LENS` per query group, `max|U_t| <= 128`
    capacity check with fallback flag, shared-KV head packing `GH*BQ <= 64`).
  - `orig_qattn_uncompacted_control` runs the *exact same kernel binary* with compaction disabled
    (padding/expanding `KEYS` to contiguous/dense tree ranges while keeping the same prefix,
    merge, query map, grid, precision, and launch configuration).
  - Supports BOTH IEEE-754 FP32 (`input_precision="ieee"`, no TF32) AND BF16/FP16 cleanly!
  - Also exposes unified FP32-safe kernels for DFS-Compact (fused/split, contig/paged),
    strong non-compacted dense early-stop (contig/paged), and Grouped Walk (fused/split, contig/paged)
    so Experiment 2 & 3 can cleanly isolate every single factor!
"""
from __future__ import annotations

import math

import numpy as np
import torch
import triton
import triton.language as tl


# ---------------------------------------------------------------------------
# 1. Shared Prefix Attention returning (O_p, natural-log LSE_p) — IEEE-safe!
# ---------------------------------------------------------------------------

@triton.jit
def _prefix_lse_contig_v2(
    q, k_pref, v_pref, o1, lse1, scale, pref_len_ptr,
    q_b, q_n, q_h, kp_b, kp_h, kp_s, vp_b, vp_h, vp_s,
    o_b, o_n, o_h, lse_b, lse_n,
    N_MAX, HQ: tl.constexpr, HKV: tl.constexpr, D: tl.constexpr,
    BQ: tl.constexpr, BK: tl.constexpr, IEEE: tl.constexpr,
):
    b = tl.program_id(0)
    h = tl.program_id(1)
    qb = tl.program_id(2)
    kv_h = h // (HQ // HKV)
    p_len = tl.load(pref_len_ptr + b)
    qi = qb * BQ + tl.arange(0, BQ)
    q_ok = qi < N_MAX
    d = tl.arange(0, D)
    qt = tl.load(q + b * q_b + qi[:, None] * q_n + h * q_h + d[None, :], mask=q_ok[:, None], other=0.0)
    m = tl.full((BQ,), -1e30, tl.float32)
    l = tl.zeros((BQ,), tl.float32)
    acc = tl.zeros((BQ, D), tl.float32)
    prec: tl.constexpr = "ieee" if IEEE else "tf32"
    for k0 in range(0, p_len, BK):
        p = k0 + tl.arange(0, BK)
        ok = p < p_len
        kt = tl.load(k_pref + b * kp_b + kv_h * kp_h + p[:, None] * kp_s + d[None, :], mask=ok[:, None], other=0.0)
        sc = tl.dot(qt, tl.trans(kt), input_precision=prec) * scale
        vis = q_ok[:, None] & ok[None, :]
        sc = tl.where(vis, sc, -float("inf"))
        mn = tl.maximum(m, tl.max(sc, 1))
        a = tl.where(m > -1e29, tl.exp(m - mn), 0.0)
        w = tl.where(vis, tl.exp(sc - mn[:, None]), 0.0)
        vt = tl.load(v_pref + b * vp_b + kv_h * vp_h + p[:, None] * vp_s + d[None, :], mask=ok[:, None], other=0.0)
        acc = acc * a[:, None] + tl.dot(w.to(vt.dtype), vt, input_precision=prec)
        l = l * a + tl.sum(w, 1)
        m = mn
    inv_l = 1.0 / tl.where(q_ok & (l > 0), l, 1.0)
    tl.store(o1 + b * o_b + qi[:, None] * o_n + h * o_h + d[None, :], (acc * inv_l[:, None]).to(o1.dtype.element_ty), mask=q_ok[:, None])
    lse_val = tl.where(l > 0, m + tl.log(tl.where(l > 0, l, 1.0)), -1e30)
    tl.store(lse1 + b * lse_b + qi * lse_n + h, lse_val, mask=q_ok)


def prefix_lse_contig(
    q: torch.Tensor,         # [B, N, HQ, D]
    k_pref: torch.Tensor,    # [B, HKV, P, D]
    v_pref: torch.Tensor,    # [B, HKV, P, D]
    o1: torch.Tensor,        # [B, N, HQ, D]
    lse1: torch.Tensor,      # [B, N, HQ] float32
    scale: float,
    *,
    bq: int = 16,
    bk: int = 64,
    num_warps: int = 4,
    pref_lens: torch.Tensor | None = None,
):
    B, N, HQ, D = q.shape
    HKV = k_pref.shape[1]
    P = k_pref.shape[2]
    if P == 0:
        o1.zero_()
        lse1.fill_(-1e30)
        return
    pl_t = pref_lens if pref_lens is not None else torch.full((B,), P, dtype=torch.int32, device=q.device)
    ieee = q.dtype == torch.float32
    bk = min(bk, 32) if (ieee and D >= 128) else bk
    ns = 1 if (ieee and D >= 128) else 2
    _prefix_lse_contig_v2[(B, HQ, math.ceil(N / bq))](
        q, k_pref, v_pref, o1, lse1, scale, pl_t,
        q.stride(0), q.stride(1), q.stride(2),
        k_pref.stride(0), k_pref.stride(1), k_pref.stride(2),
        v_pref.stride(0), v_pref.stride(1), v_pref.stride(2),
        o1.stride(0), o1.stride(1), o1.stride(2),
        lse1.stride(0), lse1.stride(1),
        N, HQ=HQ, HKV=HKV, D=D, BQ=bq, BK=bk, IEEE=ieee, num_warps=num_warps, num_stages=ns,
    )


# ---------------------------------------------------------------------------
# 2. Original MLSys QAttention (`_head_union` bitmap compaction, D=32 port!)
# ---------------------------------------------------------------------------

def build_orig_qattn_meta_gpu(
    parents_2d: torch.Tensor,   # [B, N] int32 (root=0, padded=0)
    *,
    bq: int = 16,
    gh: int = 1,
    max_anc_depth: int = 4,
    uncompacted_control: bool = False,
    n_live_2d: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, int, bool]:
    """Build GPU-resident sorted ancestor-key union `(KEYS, BITS, LENS)` for original QAttention.

    For 4-level SID trees (depth <= 3), every query group of `BQ=16` DFS-ordered queries has
    `max|U_t| <= 3 + 16 = 19 <= 32 <= 128` (guaranteed within original QAttention's 128-key cap!).
    When `uncompacted_control=True`, populates `KEYS` with the FULL local dense range `[0..N-1]`
    (same kernel binary, disabling ancestor-key compaction!).
    Returns `(keys [B, G, BK], bits [B, G, BK] int64, lens [B, G] int32, bk, overflow)`.
    """
    assert bq * gh <= 64, "int64 visibility bitmap requires BQ * GH <= 64"
    B, N = parents_2d.shape
    device = parents_2d.device
    G = math.ceil(N / bq)

    # Branchless ancestor indices for depth <= 3: [B, N, 4]
    p0 = torch.arange(N, device=device, dtype=torch.int32).unsqueeze(0).expand(B, -1)
    p1 = parents_2d
    p2 = parents_2d.gather(1, p1.long())
    p3 = parents_2d.gather(1, p2.long())

    if uncompacted_control:
        # Same kernel binary, compaction OFF: keys = [0..N-1] (dense!), exact ancestor bits!
        bk = max(16, triton.next_power_of_2(N))
        keys = torch.arange(bk, device=device, dtype=torch.int32).clamp_max(N - 1).view(1, 1, bk).expand(B, G, bk).contiguous()
        bits = torch.zeros((B, G, bk), dtype=torch.int64, device=device)
        lens = torch.full((B, G), N, dtype=torch.int32, device=device)
        # Scatter per-query ancestor bits into dense positions
        b_ar = torch.arange(B, device=device).view(B, 1).expand(B, N)
        g_ar = (p0 // bq).long()
        qrow = (p0 % bq).long()
        one64 = torch.ones((), dtype=torch.int64, device=device)
        bit_val = one64 << qrow
        # Deduplicate ancestors per query
        for anc, valid in (
            (p0, torch.ones_like(p0, dtype=torch.bool)),
            (p1, p1 != p0),
            (p2, (p2 != p1) & (p2 != p0)),
            (p3, (p3 != p2) & (p3 != p1) & (p3 != p0)),
        ):
            bits.index_put_((b_ar[valid], g_ar[valid], anc[valid].long()), bit_val[valid], accumulate=True)
        if gh > 1:
            rep = sum(1 << (h * bq) for h in range(gh))
            bits = bits * rep
        return keys, bits, lens, bk, False

    # Compact sorted ancestor-key union per group (original QAttention Eq. 4 & 7!)
    # Every group g contains queries [g*bq, min((g+1)*bq, N)).
    # Gather up to 4 ancestors per query -> [B, G, 4*bq], sort & deduplicate!
    n_pad = G * bq
    if n_pad > N:
        pad_n = n_pad - N
        def _pad(t):
            return torch.cat([t, torch.zeros((B, pad_n), dtype=torch.int32, device=device)], dim=1)
        p0p, p1p, p2p, p3p = _pad(p0), _pad(p1), _pad(p2), _pad(p3)
    else:
        p0p, p1p, p2p, p3p = p0, p1, p2, p3

    anc_grp = torch.stack([p0p, p1p, p2p, p3p], dim=-1).view(B, G, bq, 4)  # [B, G, bq, 4]
    flat_anc = anc_grp.reshape(B, G, bq * 4)
    sorted_anc, _ = torch.sort(flat_anc, dim=-1)  # [B, G, 4*bq]
    is_new = torch.ones_like(sorted_anc, dtype=torch.bool)
    is_new[:, :, 1:] = sorted_anc[:, :, 1:] != sorted_anc[:, :, :-1]
    lens = is_new.sum(dim=-1, dtype=torch.int32)  # [B, G]
    max_u = int(lens.max().item())
    overflow = max_u > 128
    bk = max(16, triton.next_power_of_2(min(max_u, 128))) if not overflow else max(16, triton.next_power_of_2(max_u))
    # Compact unique keys into front [0..lens-1]
    rank = torch.cumsum(is_new.to(torch.int32), dim=-1) - 1
    keys = torch.zeros((B, G, bk), dtype=torch.int32, device=device)
    b_g_mask = is_new & (rank < bk)
    bg_b = torch.arange(B, device=device).view(B, 1, 1).expand_as(sorted_anc)
    bg_g = torch.arange(G, device=device).view(1, G, 1).expand_as(sorted_anc)
    keys[bg_b[b_g_mask], bg_g[b_g_mask], rank[b_g_mask].long()] = sorted_anc[b_g_mask]

    # Build exact visibility bitmap: bit (h*bq + r) = 1 iff key[k] in A(g*bq + r)
    # Vectorized via [B, G, bq, bk] compare against 4 ancestors!
    eq = (
        (keys.unsqueeze(2) == anc_grp[:, :, :, 0:1])
        | (keys.unsqueeze(2) == anc_grp[:, :, :, 1:2])
        | (keys.unsqueeze(2) == anc_grp[:, :, :, 2:3])
        | (keys.unsqueeze(2) == anc_grp[:, :, :, 3:4])
    )  # [B, G, bq, bk]
    q_bit = (torch.ones(bq, dtype=torch.int64, device=device) << torch.arange(bq, dtype=torch.int64, device=device)).view(1, 1, bq, 1)
    k_ok = torch.arange(bk, device=device, dtype=torch.int32).view(1, 1, bk) < lens.unsqueeze(-1)
    bits = (eq.to(torch.int64) * q_bit).sum(dim=2)
    bits = torch.where(k_ok, bits, torch.zeros_like(bits))
    if gh > 1:
        rep = sum(1 << (h * bq) for h in range(gh))
        bits = bits * rep
    return keys.contiguous(), bits.contiguous(), lens.contiguous(), bk, overflow


@triton.jit
def _orig_qattn_split_kernel(
    q, k_tree, v_tree, keys, bits, lens, o1, lse1, out, scale,
    q_b, q_n, q_h, k_b, k_n, k_h, v_b, v_n, v_h,
    o1_b, o1_n, o1_h, lse_b, lse_n, o_b, o_n, o_h,
    N_MAX, G_MAX, BK_STRIDE, HQ: tl.constexpr, HKV: tl.constexpr, D: tl.constexpr,
    GH: tl.constexpr, BQ: tl.constexpr, BK: tl.constexpr,
    HAS_PREFIX: tl.constexpr, IEEE: tl.constexpr,
):
    """Faithful port of MLSys `_head_union` (src/mlsys_union_gqa_control.py) with split-prefix merge."""
    b = tl.program_id(0)
    hg = tl.program_id(1)
    g = tl.program_id(2)
    head_base = hg * GH
    kv_h = head_base // (HQ // HKV)

    row = tl.arange(0, GH * BQ)
    qrow = row % BQ
    h = head_base + row // BQ
    qloc = g * BQ + qrow
    live = qloc < N_MAX
    d = tl.arange(0, D)

    qt = tl.load(q + b * q_b + qloc[:, None] * q_n + h[:, None] * q_h + d[None, :], mask=live[:, None], other=0.0)
    length = tl.load(lens + b * G_MAX + g)
    m = tl.full((GH * BQ,), -1e30, tl.float32)
    l = tl.zeros((GH * BQ,), tl.float32)
    acc = tl.zeros((GH * BQ, D), tl.float32)
    prec: tl.constexpr = "ieee" if IEEE else "tf32"
    one = tl.full((), 1, tl.int64)
    k_base = (b * G_MAX + g) * BK_STRIDE

    for k0 in range(0, length, BK):
        col = k0 + tl.arange(0, BK)
        k_ok = col < length
        kloc = tl.load(keys + k_base + col, mask=k_ok, other=0)
        bword = tl.load(bits + k_base + col, mask=k_ok, other=0)
        kt = tl.load(k_tree + b * k_b + kloc[:, None] * k_n + kv_h * k_h + d[None, :], mask=k_ok[:, None], other=0.0)
        sc = tl.dot(qt, tl.trans(kt), input_precision=prec) * scale
        vis = live[:, None] & k_ok[None, :] & (((one << row[:, None]) & bword[None, :]) != 0)
        sc = tl.where(vis, sc, -float("inf"))
        mn = tl.maximum(m, tl.max(sc, 1))
        a = tl.where(m > -1e29, tl.exp(m - mn), 0.0)
        w = tl.where(vis, tl.exp(sc - mn[:, None]), 0.0)
        vt = tl.load(v_tree + b * v_b + kloc[:, None] * v_n + kv_h * v_h + d[None, :], mask=k_ok[:, None], other=0.0)
        acc = acc * a[:, None] + tl.dot(w.to(vt.dtype), vt, input_precision=prec)
        l = l * a + tl.sum(w, 1)
        m = mn

    inv_l = 1.0 / tl.where(live & (l > 0), l, 1.0)
    if HAS_PREFIX:
        l1 = tl.load(lse1 + b * lse_b + qloc * lse_n + h, mask=live, other=-1e30)
        l2 = m + tl.log(tl.where(live & (l > 0), l, 1.0))
        mx = tl.maximum(l1, l2)
        a1 = tl.exp(l1 - mx)
        a2 = tl.exp(l2 - mx)
        x1 = tl.load(o1 + b * o1_b + qloc[:, None] * o1_n + h[:, None] * o1_h + d[None, :], mask=live[:, None], other=0.0).to(tl.float32)
        res = (x1 * a1[:, None] + (acc * inv_l[:, None]) * a2[:, None]) / tl.where(live, a1 + a2, 1.0)[:, None]
        tl.store(out + b * o_b + qloc[:, None] * o_n + h[:, None] * o_h + d[None, :], res.to(out.dtype.element_ty), mask=live[:, None])
    else:
        tl.store(out + b * o_b + qloc[:, None] * o_n + h[:, None] * o_h + d[None, :], (acc * inv_l[:, None]).to(out.dtype.element_ty), mask=live[:, None])


def orig_qattn_split_contig(
    q: torch.Tensor,          # [B, N, HQ, D]
    k_tree: torch.Tensor,     # [B, N, HKV, D]
    v_tree: torch.Tensor,     # [B, N, HKV, D]
    keys: torch.Tensor,       # [B, G, BK]
    bits: torch.Tensor,       # [B, G, BK] int64
    lens: torch.Tensor,       # [B, G] int32
    o1: torch.Tensor | None,
    lse1: torch.Tensor | None,
    out: torch.Tensor,        # [B, N, HQ, D]
    scale: float,
    *,
    bq: int = 16,
    gh: int = 1,
    bk: int = 32,
    num_warps: int = 4,
):
    B, N, HQ, D = q.shape
    HKV = k_tree.shape[2]
    G = keys.shape[1]
    has_p = o1 is not None and lse1 is not None
    do1 = o1 if has_p else out
    dl1 = lse1 if has_p else lens
    ieee = q.dtype == torch.float32
    bk_stride = keys.shape[2]
    bk_tile = min(bk, 32) if (ieee and D >= 128) else min(bk, 64)
    ns = 1 if (ieee and D >= 128) else 2
    _orig_qattn_split_kernel[(B, HQ // gh, G)](
        q, k_tree, v_tree, keys, bits, lens, do1, dl1, out, scale,
        q.stride(0), q.stride(1), q.stride(2),
        k_tree.stride(0), k_tree.stride(1), k_tree.stride(2),
        v_tree.stride(0), v_tree.stride(1), v_tree.stride(2),
        do1.stride(0), do1.stride(1), do1.stride(2),
        dl1.stride(0), dl1.stride(1) if has_p else 0,
        out.stride(0), out.stride(1), out.stride(2),
        N, G_MAX=G, BK_STRIDE=bk_stride, HQ=HQ, HKV=HKV, D=D, GH=gh, BQ=bq, BK=bk_tile,
        HAS_PREFIX=has_p, IEEE=ieee, num_warps=num_warps, num_stages=ns,
    )
    return out


# ---------------------------------------------------------------------------
# 2b. IEEE-Safe Single-Tile Fused DFS-Compact (P + anc + BQ <= BK_TILE=128)
# ---------------------------------------------------------------------------

@triton.jit
def _dfs_single_tile_v2_kernel(
    q, k_pref, v_pref, k_tree, v_tree, depths_2d, anc_table, out, scale, pref_len, pref_len_ptr,
    q_b, q_n, q_h, kp_b, kp_h, kp_s, vp_b, vp_h, vp_s,
    kt_b, kt_n, kt_h, vt_b, vt_n, vt_h, o_b, o_n, o_h,
    N_MAX, G_MAX, MAX_ANC: tl.constexpr,
    HQ: tl.constexpr, HKV: tl.constexpr, D: tl.constexpr,
    BQ: tl.constexpr, BK_TILE: tl.constexpr, IEEE: tl.constexpr,
):
    b = tl.program_id(0)
    h = tl.program_id(1)
    g = tl.program_id(2)
    kv_h = h // (HQ // HKV)
    p_len = tl.load(pref_len_ptr + b)
    s = g * BQ
    qi_local = tl.arange(0, BQ)
    i = s + qi_local
    live = i < N_MAX
    d_offs = tl.arange(0, D)

    d_grp = tl.load(depths_2d + b * N_MAX + i, mask=live, other=0)
    ii = qi_local[:, None]
    jj = qi_local[None, :]
    d_for_a = tl.where((jj <= ii) & live[None, :], d_grp[None, :], 2147483647)
    a_i = tl.min(d_for_a, axis=1)
    le_mask = (jj > ii) & (d_grp[None, :] <= d_grp[:, None]) & live[None, :]
    next_le = tl.min(tl.where(le_mask, jj, BQ), axis=1)
    d_s = tl.load(depths_2d + b * N_MAX + s)

    qt = tl.load(q + b * q_b + i[:, None] * q_n + h * q_h + d_offs[None, :], mask=live[:, None], other=0.0)
    col = tl.arange(0, BK_TILE)
    is_pref = col < p_len
    anc_idx = col - pref_len
    is_anc = (col >= pref_len) & (anc_idx < d_s)
    in_idx = col - (pref_len + d_s)
    is_in = (col >= pref_len + d_s) & (in_idx < BQ) & ((s + in_idx) < N_MAX)

    anc_base = anc_table + (b * G_MAX + g) * MAX_ANC
    anc_local = tl.load(anc_base + tl.where(is_anc, anc_idx, 0), mask=is_anc, other=0)
    tree_local = tl.where(is_anc, anc_local, s + tl.maximum(in_idx, 0))
    tree_ok = is_anc | is_in

    kp = tl.load(k_pref + b * kp_b + kv_h * kp_h + col[:, None] * kp_s + d_offs[None, :], mask=is_pref[:, None], other=0.0)
    kt_l = tl.load(k_tree + b * kt_b + tree_local[:, None] * kt_n + kv_h * kt_h + d_offs[None, :], mask=tree_ok[:, None], other=0.0)
    kt = tl.where(is_pref[:, None], kp, kt_l)

    prec: tl.constexpr = "ieee" if IEEE else "tf32"
    sc = tl.dot(qt, tl.trans(kt), input_precision=prec) * scale
    in_clamped = tl.maximum(tl.minimum(in_idx, BQ - 1), 0)
    nl_col = tl.sum(tl.where(in_clamped[:, None] == tl.arange(0, BQ)[None, :], next_le[None, :], 0), axis=1)
    vis = live[:, None] & (
        is_pref[None, :]
        | (is_anc[None, :] & (anc_idx[None, :] < a_i[:, None]))
        | (is_in[None, :] & (in_idx[None, :] <= qi_local[:, None]) & (qi_local[:, None] < nl_col[None, :]))
    )
    sc = tl.where(vis, sc, -float("inf"))
    mn = tl.max(sc, axis=1)
    w = tl.where(vis, tl.exp(sc - mn[:, None]), 0.0)
    l = tl.sum(w, axis=1)

    vp = tl.load(v_pref + b * vp_b + kv_h * vp_h + col[:, None] * vp_s + d_offs[None, :], mask=is_pref[:, None], other=0.0)
    vt_l = tl.load(v_tree + b * vt_b + tree_local[:, None] * vt_n + kv_h * vt_h + d_offs[None, :], mask=tree_ok[:, None], other=0.0)
    vt = tl.where(is_pref[:, None], vp, vt_l)
    acc = tl.dot(w.to(vt.dtype), vt, input_precision=prec)
    res = acc / tl.where(live, l, 1.0)[:, None]
    tl.store(out + b * o_b + i[:, None] * o_n + h * o_h + d_offs[None, :], res.to(out.dtype.element_ty), mask=live[:, None])


def dfs_single_tile_v2(
    q: torch.Tensor,
    k_pref: torch.Tensor,
    v_pref: torch.Tensor,
    k_tree: torch.Tensor,
    v_tree: torch.Tensor,
    depths_2d: torch.Tensor,
    anc_table: torch.Tensor,
    out: torch.Tensor,
    scale: float,
    *,
    bq: int = 16,
    bk_tile: int = 128,
    num_warps: int = 4,
    pref_lens: torch.Tensor | None = None,
):
    B, N, HQ, D = q.shape
    HKV = k_tree.shape[2]
    P = k_pref.shape[2]
    max_anc = anc_table.shape[2]
    assert P + max_anc + bq <= bk_tile, f"single tile overflow: {P}+{max_anc}+{bq} > {bk_tile}"
    pl_t = pref_lens if pref_lens is not None else torch.full((B,), P, dtype=torch.int32, device=q.device)
    ieee = q.dtype == torch.float32
    _dfs_single_tile_v2_kernel[(B, HQ, anc_table.shape[1])](
        q, k_pref, v_pref, k_tree, v_tree, depths_2d, anc_table, out, scale, P, pl_t,
        q.stride(0), q.stride(1), q.stride(2),
        k_pref.stride(0), k_pref.stride(1), k_pref.stride(2),
        v_pref.stride(0), v_pref.stride(1), v_pref.stride(2),
        k_tree.stride(0), k_tree.stride(1), k_tree.stride(2),
        v_tree.stride(0), v_tree.stride(1), v_tree.stride(2),
        out.stride(0), out.stride(1), out.stride(2),
        N, G_MAX=anc_table.shape[1], MAX_ANC=max_anc,
        HQ=HQ, HKV=HKV, D=D, BQ=bq, BK_TILE=bk_tile, IEEE=ieee, num_warps=num_warps,
    )
    return out


# ---------------------------------------------------------------------------
# 3. Unified DFS-Compact (Fused or Split, Contiguous), Strong Dense-ES, & Grouped Walk
#    All IEEE-754 FP32 safe!
# ---------------------------------------------------------------------------

@triton.jit
def _dfs_compact_contig_v2_kernel(
    q, k_pref, v_pref, k_tree, v_tree, depths, anc_table, o1, lse1, out, scale, pref_len_ptr,
    q_b, q_n, q_h, kp_b, kp_h, kp_s, vp_b, vp_h, vp_s,
    kt_b, kt_n, kt_h, vt_b, vt_n, vt_h,
    o1_b, o1_n, o1_h, lse_b, lse_n, o_b, o_n, o_h,
    N_MAX, G_MAX, MAX_ANC: tl.constexpr,
    HQ: tl.constexpr, HKV: tl.constexpr, D: tl.constexpr,
    BQ: tl.constexpr, BK_PREF: tl.constexpr,
    FUSED_PREF: tl.constexpr, IEEE: tl.constexpr,
):
    b = tl.program_id(0)
    h = tl.program_id(1)
    g = tl.program_id(2)
    kv_h = h // (HQ // HKV)
    s = g * BQ
    qi_local = tl.arange(0, BQ)
    i = s + qi_local
    live = i < N_MAX
    d_offs = tl.arange(0, D)

    d_grp = tl.load(depths + b * N_MAX + i, mask=live, other=0)
    ii = qi_local[:, None]
    jj = qi_local[None, :]
    d_for_a = tl.where((jj <= ii) & live[None, :], d_grp[None, :], 2147483647)
    a_i = tl.min(d_for_a, axis=1)
    le_mask = (jj > ii) & (d_grp[None, :] <= d_grp[:, None]) & live[None, :]
    next_le = tl.min(tl.where(le_mask, jj, BQ), axis=1)
    d_s = tl.load(depths + b * N_MAX + s)

    qt = tl.load(q + b * q_b + i[:, None] * q_n + h * q_h + d_offs[None, :], mask=live[:, None], other=0.0)
    m = tl.full((BQ,), -1e30, tl.float32)
    l = tl.zeros((BQ,), tl.float32)
    acc = tl.zeros((BQ, D), tl.float32)
    prec: tl.constexpr = "ieee" if IEEE else "tf32"

    # Optional fused prefix scan
    if FUSED_PREF:
        p_len = tl.load(pref_len_ptr + b)
        for k0 in range(0, p_len, BK_PREF):
            p = k0 + tl.arange(0, BK_PREF)
            ok = p < p_len
            kt = tl.load(k_pref + b * kp_b + kv_h * kp_h + p[:, None] * kp_s + d_offs[None, :], mask=ok[:, None], other=0.0)
            sc = tl.dot(qt, tl.trans(kt), input_precision=prec) * scale
            vis = live[:, None] & ok[None, :]
            sc = tl.where(vis, sc, -float("inf"))
            mn = tl.maximum(m, tl.max(sc, 1))
            a = tl.where(m > -1e29, tl.exp(m - mn), 0.0)
            w = tl.where(vis, tl.exp(sc - mn[:, None]), 0.0)
            vt = tl.load(v_pref + b * vp_b + kv_h * vp_h + p[:, None] * vp_s + d_offs[None, :], mask=ok[:, None], other=0.0)
            acc = acc * a[:, None] + tl.dot(w.to(vt.dtype), vt, input_precision=prec)
            l = l * a + tl.sum(w, 1)
            m = mn

    # In-group consecutive DFS keys [s .. s + BQ - 1]
    k_ok = i < N_MAX
    kt = tl.load(k_tree + b * kt_b + i[:, None] * kt_n + kv_h * kt_h + d_offs[None, :], mask=k_ok[:, None], other=0.0)
    sc = tl.dot(qt, tl.trans(kt), input_precision=prec) * scale
    vis_in = live[:, None] & k_ok[None, :] & (jj <= ii) & (ii < next_le[None, :])
    sc = tl.where(vis_in, sc, -float("inf"))
    mn = tl.maximum(m, tl.max(sc, 1))
    a = tl.where(m > -1e29, tl.exp(m - mn), 0.0)
    w = tl.where(vis_in, tl.exp(sc - mn[:, None]), 0.0)
    vt = tl.load(v_tree + b * vt_b + i[:, None] * vt_n + kv_h * vt_h + d_offs[None, :], mask=k_ok[:, None], other=0.0)
    acc = acc * a[:, None] + tl.dot(w.to(vt.dtype), vt, input_precision=prec)
    l = l * a + tl.sum(w, 1)
    m = mn

    # Bounded strict ancestors (d_s <= 3 for 4-level SID trees!)
    qt_f = qt.to(tl.float32)
    anc_base = anc_table + (b * G_MAX + g) * MAX_ANC
    for ak in range(0, MAX_ANC):
        a_live = live & (ak < a_i) & (ak < d_s)
        anc_loc = tl.load(anc_base + ak, mask=ak < d_s, other=0)
        kt_a = tl.load(k_tree + b * kt_b + anc_loc * kt_n + kv_h * kt_h + d_offs).to(tl.float32)
        sc_a = tl.sum(qt_f * kt_a[None, :], axis=1) * scale
        sc_a = tl.where(a_live, sc_a, -float("inf"))
        mn_a = tl.maximum(m, sc_a)
        al_a = tl.where(m > -1e29, tl.exp(m - mn_a), 0.0)
        w_a = tl.where(a_live, tl.exp(sc_a - mn_a), 0.0)
        vt_a = tl.load(v_tree + b * vt_b + anc_loc * vt_n + kv_h * vt_h + d_offs).to(tl.float32)
        acc = acc * al_a[:, None] + w_a[:, None] * vt_a[None, :]
        l = l * al_a + w_a
        m = mn_a

    inv_l = 1.0 / tl.where(live & (l > 0), l, 1.0)
    if not FUSED_PREF:
        l1 = tl.load(lse1 + b * lse_b + i * lse_n + h, mask=live, other=-1e30)
        l2 = m + tl.log(tl.where(live & (l > 0), l, 1.0))
        mx = tl.maximum(l1, l2)
        a1 = tl.exp(l1 - mx)
        a2 = tl.exp(l2 - mx)
        x1 = tl.load(o1 + b * o1_b + i[:, None] * o1_n + h * o1_h + d_offs[None, :], mask=live[:, None], other=0.0).to(tl.float32)
        res = (x1 * a1[:, None] + (acc * inv_l[:, None]) * a2[:, None]) / tl.where(live, a1 + a2, 1.0)[:, None]
        tl.store(out + b * o_b + i[:, None] * o_n + h * o_h + d_offs[None, :], res.to(out.dtype.element_ty), mask=live[:, None])
    else:
        tl.store(out + b * o_b + i[:, None] * o_n + h * o_h + d_offs[None, :], (acc * inv_l[:, None]).to(out.dtype.element_ty), mask=live[:, None])


def dfs_compact_contig_v2(
    q: torch.Tensor,          # [B, N, HQ, D]
    k_pref: torch.Tensor,     # [B, HKV, P, D]
    v_pref: torch.Tensor,     # [B, HKV, P, D]
    k_tree: torch.Tensor,     # [B, N, HKV, D]
    v_tree: torch.Tensor,     # [B, N, HKV, D]
    depths_2d: torch.Tensor,  # [B, N] int32
    anc_table: torch.Tensor,  # [B, G, MAX_ANC] int32
    out: torch.Tensor,        # [B, N, HQ, D]
    scale: float,
    *,
    fused_prefix: bool = True,
    o1: torch.Tensor | None = None,
    lse1: torch.Tensor | None = None,
    bq: int = 16,
    bk_pref: int = 64,
    num_warps: int = 4,
    pref_lens: torch.Tensor | None = None,
):
    B, N, HQ, D = q.shape
    HKV = k_tree.shape[2]
    P = k_pref.shape[2]
    G = anc_table.shape[1]
    MAX_ANC = anc_table.shape[2]
    pl_t = pref_lens if pref_lens is not None else torch.full((B,), P, dtype=torch.int32, device=q.device)
    ieee = q.dtype == torch.float32
    do1 = o1 if (not fused_prefix and o1 is not None) else out
    dl1 = lse1 if (not fused_prefix and lse1 is not None) else depths_2d
    bk_pref = min(bk_pref, 32) if (ieee and D >= 128) else bk_pref
    ns = 1 if (ieee and D >= 128) else 2
    _dfs_compact_contig_v2_kernel[(B, HQ, G)](
        q, k_pref, v_pref, k_tree, v_tree, depths_2d, anc_table, do1, dl1, out, scale, pl_t,
        q.stride(0), q.stride(1), q.stride(2),
        k_pref.stride(0), k_pref.stride(1), k_pref.stride(2),
        v_pref.stride(0), v_pref.stride(1), v_pref.stride(2),
        k_tree.stride(0), k_tree.stride(1), k_tree.stride(2),
        v_tree.stride(0), v_tree.stride(1), v_tree.stride(2),
        do1.stride(0), do1.stride(1), do1.stride(2),
        dl1.stride(0), dl1.stride(1) if not fused_prefix else 0,
        out.stride(0), out.stride(1), out.stride(2),
        N, G_MAX=G, MAX_ANC=MAX_ANC, HQ=HQ, HKV=HKV, D=D, BQ=bq, BK_PREF=bk_pref,
        FUSED_PREF=fused_prefix, IEEE=ieee, num_warps=num_warps, num_stages=ns,
    )
    return out


# ---------------------------------------------------------------------------
# 4. Contiguous Grouped Walk (Fused or Split, IEEE-safe!)
# ---------------------------------------------------------------------------

@triton.jit
def _grouped_walk_contig_v2_kernel(
    q, k_pref, v_pref, k_tree, v_tree, parents_2d, o1, lse1, out, scale, pref_len_ptr,
    q_b, q_n, q_h, kp_b, kp_h, kp_s, vp_b, vp_h, vp_s,
    kt_b, kt_n, kt_h, vt_b, vt_n, vt_h,
    o1_b, o1_n, o1_h, lse_b, lse_n, o_b, o_n, o_h,
    N_MAX, HQ: tl.constexpr, HKV: tl.constexpr, D: tl.constexpr,
    BQ: tl.constexpr, BK_PREF: tl.constexpr, MAX_DEPTH: tl.constexpr,
    FUSED_PREF: tl.constexpr, IEEE: tl.constexpr,
):
    b = tl.program_id(0)
    h = tl.program_id(1)
    g = tl.program_id(2)
    kv_h = h // (HQ // HKV)
    i = g * BQ + tl.arange(0, BQ)
    live = i < N_MAX
    d_offs = tl.arange(0, D)

    qt = tl.load(q + b * q_b + i[:, None] * q_n + h * q_h + d_offs[None, :], mask=live[:, None], other=0.0)
    m = tl.full((BQ,), -1e30, tl.float32)
    l = tl.zeros((BQ,), tl.float32)
    acc = tl.zeros((BQ, D), tl.float32)
    prec: tl.constexpr = "ieee" if IEEE else "tf32"

    if FUSED_PREF:
        p_len = tl.load(pref_len_ptr + b)
        for k0 in range(0, p_len, BK_PREF):
            p = k0 + tl.arange(0, BK_PREF)
            ok = p < p_len
            kt = tl.load(k_pref + b * kp_b + kv_h * kp_h + p[:, None] * kp_s + d_offs[None, :], mask=ok[:, None], other=0.0)
            sc = tl.dot(qt, tl.trans(kt), input_precision=prec) * scale
            vis = live[:, None] & ok[None, :]
            sc = tl.where(vis, sc, -float("inf"))
            mn = tl.maximum(m, tl.max(sc, 1))
            a = tl.where(m > -1e29, tl.exp(m - mn), 0.0)
            w = tl.where(vis, tl.exp(sc - mn[:, None]), 0.0)
            vt = tl.load(v_pref + b * vp_b + kv_h * vp_h + p[:, None] * vp_s + d_offs[None, :], mask=ok[:, None], other=0.0)
            acc = acc * a[:, None] + tl.dot(w.to(vt.dtype), vt, input_precision=prec)
            l = l * a + tl.sum(w, 1)
            m = mn

    qt_f = qt.to(tl.float32)
    cur = i.to(tl.int32)
    prev = tl.full((BQ,), -1, tl.int32)
    active = live
    step = 0
    while (step <= MAX_DEPTH) & (tl.sum(active.to(tl.int32), 0) > 0):
        kt = tl.load(k_tree + b * kt_b + cur[:, None] * kt_n + kv_h * kt_h + d_offs[None, :], mask=active[:, None], other=0.0).to(tl.float32)
        vt = tl.load(v_tree + b * vt_b + cur[:, None] * vt_n + kv_h * vt_h + d_offs[None, :], mask=active[:, None], other=0.0).to(tl.float32)
        sc = tl.sum(qt_f * kt, axis=1) * scale
        sc = tl.where(active, sc, -float("inf"))
        mn = tl.maximum(m, sc)
        a = tl.where(m > -1e29, tl.exp(m - mn), 0.0)
        w = tl.where(active, tl.exp(sc - mn), 0.0)
        acc = acc * a[:, None] + w[:, None] * vt
        l = l * a + w
        m = mn
        prev = cur
        cur = tl.load(parents_2d + b * N_MAX + cur, mask=active, other=0)
        active = live & (cur != prev)
        step += 1

    inv_l = 1.0 / tl.where(live & (l > 0), l, 1.0)
    if not FUSED_PREF:
        l1 = tl.load(lse1 + b * lse_b + i * lse_n + h, mask=live, other=-1e30)
        l2 = m + tl.log(tl.where(live & (l > 0), l, 1.0))
        mx = tl.maximum(l1, l2)
        a1 = tl.exp(l1 - mx)
        a2 = tl.exp(l2 - mx)
        x1 = tl.load(o1 + b * o1_b + i[:, None] * o1_n + h * o1_h + d_offs[None, :], mask=live[:, None], other=0.0).to(tl.float32)
        res = (x1 * a1[:, None] + (acc * inv_l[:, None]) * a2[:, None]) / tl.where(live, a1 + a2, 1.0)[:, None]
        tl.store(out + b * o_b + i[:, None] * o_n + h * o_h + d_offs[None, :], res.to(out.dtype.element_ty), mask=live[:, None])
    else:
        tl.store(out + b * o_b + i[:, None] * o_n + h * o_h + d_offs[None, :], (acc * inv_l[:, None]).to(out.dtype.element_ty), mask=live[:, None])


def grouped_walk_contig_v2(
    q: torch.Tensor,
    k_pref: torch.Tensor,
    v_pref: torch.Tensor,
    k_tree: torch.Tensor,
    v_tree: torch.Tensor,
    parents_2d: torch.Tensor,
    out: torch.Tensor,
    scale: float,
    *,
    fused_prefix: bool = True,
    o1: torch.Tensor | None = None,
    lse1: torch.Tensor | None = None,
    bq: int = 16,
    bk_pref: int = 64,
    max_depth: int = 3,
    num_warps: int = 4,
    pref_lens: torch.Tensor | None = None,
):
    B, N, HQ, D = q.shape
    HKV = k_tree.shape[2]
    P = k_pref.shape[2]
    pl_t = pref_lens if pref_lens is not None else torch.full((B,), P, dtype=torch.int32, device=q.device)
    ieee = q.dtype == torch.float32
    do1 = o1 if (not fused_prefix and o1 is not None) else out
    dl1 = lse1 if (not fused_prefix and lse1 is not None) else parents_2d
    bk_pref = min(bk_pref, 32) if (ieee and D >= 128) else bk_pref
    ns = 1 if (ieee and D >= 128) else 2
    _grouped_walk_contig_v2_kernel[(B, HQ, math.ceil(N / bq))](
        q, k_pref, v_pref, k_tree, v_tree, parents_2d, do1, dl1, out, scale, pl_t,
        q.stride(0), q.stride(1), q.stride(2),
        k_pref.stride(0), k_pref.stride(1), k_pref.stride(2),
        v_pref.stride(0), v_pref.stride(1), v_pref.stride(2),
        k_tree.stride(0), k_tree.stride(1), k_tree.stride(2),
        v_tree.stride(0), v_tree.stride(1), v_tree.stride(2),
        do1.stride(0), do1.stride(1), do1.stride(2),
        dl1.stride(0), dl1.stride(1) if not fused_prefix else 0,
        out.stride(0), out.stride(1), out.stride(2),
        N, HQ=HQ, HKV=HKV, D=D, BQ=bq, BK_PREF=bk_pref, MAX_DEPTH=max_depth,
        FUSED_PREF=fused_prefix, IEEE=ieee, num_warps=num_warps, num_stages=ns,
    )
    return out


# ---------------------------------------------------------------------------
# 5. Strong Non-Compacted Dense Early-Stop Control (Contiguous, Split or Fused)
# ---------------------------------------------------------------------------

@triton.jit
def _dense_es_contig_v2_kernel(
    q, k_pref, v_pref, k_tree, v_tree, masks_2d, o1, lse1, out, scale, pref_len_ptr,
    q_b, q_n, q_h, kp_b, kp_h, kp_s, vp_b, vp_h, vp_s,
    kt_b, kt_n, kt_h, vt_b, vt_n, vt_h,
    o1_b, o1_n, o1_h, lse_b, lse_n, o_b, o_n, o_h,
    N_MAX, NW: tl.constexpr, HQ: tl.constexpr, HKV: tl.constexpr, D: tl.constexpr,
    BQ: tl.constexpr, BK: tl.constexpr, FUSED_PREF: tl.constexpr, IEEE: tl.constexpr,
):
    b = tl.program_id(0)
    h = tl.program_id(1)
    g = tl.program_id(2)
    kv_h = h // (HQ // HKV)
    i = g * BQ + tl.arange(0, BQ)
    live = i < N_MAX
    max_q = tl.minimum((g + 1) * BQ, N_MAX)
    d_offs = tl.arange(0, D)

    qt = tl.load(q + b * q_b + i[:, None] * q_n + h * q_h + d_offs[None, :], mask=live[:, None], other=0.0)
    m = tl.full((BQ,), -1e30, tl.float32)
    l = tl.zeros((BQ,), tl.float32)
    acc = tl.zeros((BQ, D), tl.float32)
    prec: tl.constexpr = "ieee" if IEEE else "tf32"

    if FUSED_PREF:
        p_len = tl.load(pref_len_ptr + b)
        for k0 in range(0, p_len, BK):
            p = k0 + tl.arange(0, BK)
            ok = p < p_len
            kt = tl.load(k_pref + b * kp_b + kv_h * kp_h + p[:, None] * kp_s + d_offs[None, :], mask=ok[:, None], other=0.0)
            sc = tl.dot(qt, tl.trans(kt), input_precision=prec) * scale
            vis = live[:, None] & ok[None, :]
            sc = tl.where(vis, sc, -float("inf"))
            mn = tl.maximum(m, tl.max(sc, 1))
            a = tl.where(m > -1e29, tl.exp(m - mn), 0.0)
            w = tl.where(vis, tl.exp(sc - mn[:, None]), 0.0)
            vt = tl.load(v_pref + b * vp_b + kv_h * vp_h + p[:, None] * vp_s + d_offs[None, :], mask=ok[:, None], other=0.0)
            acc = acc * a[:, None] + tl.dot(w.to(vt.dtype), vt, input_precision=prec)
            l = l * a + tl.sum(w, 1)
            m = mn

    # Dense tree scan with DFS early stop (only blocks overlapping [0, max_q)!)
    for k0 in range(0, max_q, 32):
        j = k0 + tl.arange(0, 32)
        ok = j < max_q
        kt = tl.load(k_tree + b * kt_b + j[:, None] * kt_n + kv_h * kt_h + d_offs[None, :], mask=ok[:, None], other=0.0)
        sc = tl.dot(qt, tl.trans(kt), input_precision=prec) * scale
        wd = tl.load(masks_2d + (b * N_MAX + i) * NW + (k0 // 32), mask=live, other=0)
        vis = live[:, None] & ok[None, :] & (j[None, :] <= i[:, None]) & (((wd[:, None] >> (j % 32)[None, :]) & 1) != 0)
        sc = tl.where(vis, sc, -float("inf"))
        mn = tl.maximum(m, tl.max(sc, 1))
        a = tl.where(m > -1e29, tl.exp(m - mn), 0.0)
        w = tl.where(vis, tl.exp(sc - mn[:, None]), 0.0)
        vt = tl.load(v_tree + b * vt_b + j[:, None] * vt_n + kv_h * vt_h + d_offs[None, :], mask=ok[:, None], other=0.0)
        acc = acc * a[:, None] + tl.dot(w.to(vt.dtype), vt, input_precision=prec)
        l = l * a + tl.sum(w, 1)
        m = mn

    inv_l = 1.0 / tl.where(live & (l > 0), l, 1.0)
    if not FUSED_PREF:
        l1 = tl.load(lse1 + b * lse_b + i * lse_n + h, mask=live, other=-1e30)
        l2 = m + tl.log(tl.where(live & (l > 0), l, 1.0))
        mx = tl.maximum(l1, l2)
        a1 = tl.exp(l1 - mx)
        a2 = tl.exp(l2 - mx)
        x1 = tl.load(o1 + b * o1_b + i[:, None] * o1_n + h * o1_h + d_offs[None, :], mask=live[:, None], other=0.0).to(tl.float32)
        res = (x1 * a1[:, None] + (acc * inv_l[:, None]) * a2[:, None]) / tl.where(live, a1 + a2, 1.0)[:, None]
        tl.store(out + b * o_b + i[:, None] * o_n + h * o_h + d_offs[None, :], res.to(out.dtype.element_ty), mask=live[:, None])
    else:
        tl.store(out + b * o_b + i[:, None] * o_n + h * o_h + d_offs[None, :], (acc * inv_l[:, None]).to(out.dtype.element_ty), mask=live[:, None])


def dense_es_contig_v2(
    q: torch.Tensor,
    k_pref: torch.Tensor,
    v_pref: torch.Tensor,
    k_tree: torch.Tensor,
    v_tree: torch.Tensor,
    masks_packed: torch.Tensor,  # [B * N, NW] int32
    out: torch.Tensor,
    scale: float,
    *,
    fused_prefix: bool = False,
    o1: torch.Tensor | None = None,
    lse1: torch.Tensor | None = None,
    bq: int = 16,
    bk_pref: int = 64,
    num_warps: int = 4,
    pref_lens: torch.Tensor | None = None,
):
    B, N, HQ, D = q.shape
    HKV = k_tree.shape[2]
    P = k_pref.shape[2]
    NW = masks_packed.shape[1]
    pl_t = pref_lens if pref_lens is not None else torch.full((B,), P, dtype=torch.int32, device=q.device)
    ieee = q.dtype == torch.float32
    do1 = o1 if (not fused_prefix and o1 is not None) else out
    dl1 = lse1 if (not fused_prefix and lse1 is not None) else masks_packed
    _dense_es_contig_v2_kernel[(B, HQ, math.ceil(N / bq))](
        q, k_pref, v_pref, k_tree, v_tree, masks_packed, do1, dl1, out, scale, pl_t,
        q.stride(0), q.stride(1), q.stride(2),
        k_pref.stride(0), k_pref.stride(1), k_pref.stride(2),
        v_pref.stride(0), v_pref.stride(1), v_pref.stride(2),
        k_tree.stride(0), k_tree.stride(1), k_tree.stride(2),
        v_tree.stride(0), v_tree.stride(1), v_tree.stride(2),
        do1.stride(0), do1.stride(1), do1.stride(2),
        dl1.stride(0), dl1.stride(1) if not fused_prefix else 0,
        out.stride(0), out.stride(1), out.stride(2),
        N, NW=NW, HQ=HQ, HKV=HKV, D=D, BQ=bq, BK=bk_pref,
        FUSED_PREF=fused_prefix, IEEE=ieee, num_warps=num_warps,
    )
    return out


def build_anc_table_v2_gpu(parents_2d: torch.Tensor, depths_2d: torch.Tensor, *, bq: int = 16, max_anc: int = 3) -> torch.Tensor:
    """Vectorized GPU builder for `[B, G, max_anc]` strict-ancestor table (zero Python loop!)."""
    B, N = parents_2d.shape
    device = parents_2d.device
    G = math.ceil(N / bq)
    s_idx = torch.arange(G, device=device, dtype=torch.long) * bq
    p1 = parents_2d[:, s_idx]                   # immediate parent (for d=1,2,3)
    p2 = parents_2d.gather(1, p1.long())        # grandparent (for d=2,3)
    p3 = parents_2d.gather(1, p2.long())        # great-grandparent (for d=3)
    ds = depths_2d[:, s_idx]
    # Order from depth 0 (root) -> depth d_s-1:
    # d_s==1: [p1, 0, 0]
    # d_s==2: [p2, p1, 0]
    # d_s==3: [p3, p2, p1]
    a0 = torch.where(ds == 3, p3, torch.where(ds == 2, p2, torch.where(ds == 1, p1, torch.zeros_like(p1))))
    a1 = torch.where(ds == 3, p2, torch.where(ds == 2, p1, torch.zeros_like(p1)))
    a2 = torch.where(ds == 3, p1, torch.zeros_like(p1))
    out = torch.stack([a0, a1, a2], dim=-1)
    if max_anc != 3:
        pad = torch.zeros((B, G, max_anc - 3), dtype=torch.int32, device=device)
        out = torch.cat([out, pad], dim=-1)
    return out.contiguous()


# ---------------------------------------------------------------------------
# 6. IEEE-Safe Paged Wrappers for `rel_spancast`, `ctrl_dense_es_paged`, `dfs_compact_paged`
#    (Leaves frozen Stage 1-4 `baselines.py` / `dfs_compact_attention.py` untouched!)
# ---------------------------------------------------------------------------

@triton.jit
def _triton_prefix_lse_v2_kernel(
    q, k_pref, v_pref, cu, start, o1, lse1, scale,
    q_t, q_h, kp_b, kp_h, kp_s, vp_b, vp_h, vp_s, o_t, o_h, lse_h,
    GQ: tl.constexpr, GS: tl.constexpr, NS: tl.constexpr, D: tl.constexpr,
    BQ: tl.constexpr, BK: tl.constexpr, IEEE: tl.constexpr,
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
    d = tl.arange(0, D)
    qt = tl.load(q + t[:, None] * q_t + h[:, None] * q_h + d[None, :], mask=live[:, None], other=0.0)
    m = tl.full((R,), -1e30, tl.float32)
    l = tl.zeros((R,), tl.float32)
    acc = tl.zeros((R, D), tl.float32)
    prec: tl.constexpr = "ieee" if IEEE else "tf32"
    for k0 in range(0, s0, BK):
        p = k0 + tl.arange(0, BK)
        ok = p < s0
        kt = tl.load(k_pref + r * kp_b + g * kp_h + p[:, None] * kp_s + d[None, :], mask=ok[:, None], other=0.0)
        sc = tl.dot(qt, tl.trans(kt), input_precision=prec) * scale
        sc = tl.where(live[:, None] & ok[None, :], sc, -float("inf"))
        mn = tl.maximum(m, tl.max(sc, 1))
        a = tl.where(m > -1e29, tl.exp(m - mn), 0.0)
        w = tl.where(live[:, None] & ok[None, :], tl.exp(sc - mn[:, None]), 0.0)
        vt = tl.load(v_pref + r * vp_b + g * vp_h + p[:, None] * vp_s + d[None, :], mask=ok[:, None], other=0.0)
        acc = acc * a[:, None] + tl.dot(w.to(vt.dtype), vt, input_precision=prec)
        l = l * a + tl.sum(w, 1)
        m = mn
    inv_l = 1.0 / tl.where(live & (l > 0), l, 1.0)
    tl.store(o1 + t[:, None] * o_t + h[:, None] * o_h + d[None, :], (acc * inv_l[:, None]).to(o1.dtype.element_ty), mask=live[:, None])
    tl.store(lse1 + h * lse_h + t, tl.where(l > 0, m + tl.log(tl.where(l > 0, l, 1.0)), -1e30), mask=live)


def triton_prefix_lse_v2(
    q, k_pref, v_pref, cu, start, o1, lse1, scale, most,
    *, bq=16, bk=32, max_gs=4, num_warps=4,
):
    T, H, D = q.shape
    B, HKV, _, _ = k_pref.shape
    GQ = H // HKV
    GS = min(triton.next_power_of_2(GQ), max_gs)
    NS = math.ceil(GQ / GS)
    ieee = q.dtype == torch.float32
    _triton_prefix_lse_v2_kernel[(B, HKV * NS, math.ceil(most / bq))](
        q, k_pref, v_pref, cu, start, o1, lse1, scale,
        q.stride(0), q.stride(1),
        k_pref.stride(0), k_pref.stride(1), k_pref.stride(2),
        v_pref.stride(0), v_pref.stride(1), v_pref.stride(2),
        o1.stride(0), o1.stride(1), lse1.stride(0),
        GQ=GQ, GS=GS, NS=NS, D=D, BQ=bq, BK=bk, IEEE=ieee, num_warps=num_warps,
    )
    return o1, lse1


@triton.jit
def _spancast_tree_part_v2_kernel(
    q, kv, bt, masks, cu, start, o1, lse1, out, scale,
    bt_stride, kv_b, kv_h, kv_n, q_t, q_h, o_t, o_h, lse_h,
    GQ: tl.constexpr, GS: tl.constexpr, NS: tl.constexpr, D: tl.constexpr,
    BS: tl.constexpr, BQ: tl.constexpr, BK: tl.constexpr, NB: tl.constexpr, NW: tl.constexpr,
    HAS_PREFIX: tl.constexpr, IEEE: tl.constexpr,
):
    r = tl.program_id(0); gs = tl.program_id(1); g = gs // NS; sub = gs % NS; b = tl.program_id(2)
    c0 = tl.load(cu + r); n = tl.load(cu + r + 1) - c0; s0 = tl.load(start + r)
    R: tl.constexpr = BQ * GS; row = tl.arange(0, R)
    i = b * BQ + row // GS; jh = sub * GS + (row % GS); h = g * GQ + jh
    live = (i < n) & (jh < GQ); t = c0 + i; qa = s0 + i
    d = tl.arange(0, D)
    qt = tl.load(q + t[:, None] * q_t + h[:, None] * q_h + d[None, :], mask=live[:, None], other=0.0)
    m = tl.full((R,), -1e30, tl.float32); l = tl.zeros((R,), tl.float32)
    acc = tl.zeros((R, D), tl.float32)
    prec: tl.constexpr = "ieee" if IEEE else "tf32"
    for k0 in range(0, NB, BK):
        j = k0 + tl.arange(0, BK); p = s0 + j; ok = j < n
        off = tl.load(bt + r * bt_stride + p // BS, mask=ok, other=0).to(tl.int64) * kv_b + g * kv_h + (p % BS) * kv_n
        kt = tl.load(kv + off[:, None] + d[None, :], mask=ok[:, None], other=0.0)
        sc = tl.dot(qt, tl.trans(kt), input_precision=prec) * scale
        wd = tl.load(masks + t * NW + k0 // BK, mask=live, other=0)
        vis = live[:, None] & ok[None, :] & (p[None, :] <= qa[:, None]) & (((wd[:, None] >> (j % BK)[None, :]) & 1) != 0)
        sc = tl.where(vis, sc, -float("inf"))
        mn = tl.maximum(m, tl.max(sc, 1))
        a = tl.where(m > -1e29, tl.exp(m - mn), 0.0)
        w = tl.where(vis, tl.exp(sc - mn[:, None]), 0.0)
        vt = tl.load(kv + off[:, None] + D + d[None, :], mask=ok[:, None], other=0.0)
        acc = acc * a[:, None] + tl.dot(w.to(vt.dtype), vt, input_precision=prec)
        l = l * a + tl.sum(w, 1); m = mn
    inv_l = 1.0 / tl.where(live & (l > 0), l, 1.0)
    if HAS_PREFIX:
        l1 = tl.load(lse1 + h * lse_h + t, mask=live, other=-1e30)
        x1 = tl.load(o1 + t[:, None] * o_t + h[:, None] * o_h + d[None, :], mask=live[:, None], other=0.0).to(tl.float32)
        l2 = m + tl.log(tl.where(live & (l > 0), l, 1.0)); mx = tl.maximum(l1, l2)
        a1 = tl.exp(l1 - mx); a2 = tl.exp(l2 - mx)
        res = (x1 * a1[:, None] + acc * inv_l[:, None] * a2[:, None]) / tl.where(live, a1 + a2, 1.0)[:, None]
        tl.store(out + t[:, None] * o_t + h[:, None] * o_h + d[None, :], res.to(out.dtype.element_ty), mask=live[:, None])
    else:
        tl.store(out + t[:, None] * o_t + h[:, None] * o_h + d[None, :], (acc * inv_l[:, None]).to(out.dtype.element_ty), mask=live[:, None])


def spancast_dense_tree_part_v2(
    q, kv_cache, block_table, masks, cu, start, out, scale, most,
    *, o1=None, lse1=None, bq=16, bk=32, max_gs=4, num_warps=4,
):
    T, H, D = q.shape
    _, KVH, BS, _ = kv_cache.shape
    NB = math.ceil(most / bk) * bk
    GQ = H // KVH
    GS = min(triton.next_power_of_2(GQ), max_gs)
    NS = math.ceil(GQ / GS)
    has_prefix = o1 is not None and lse1 is not None
    ieee = q.dtype == torch.float32
    _spancast_tree_part_v2_kernel[(cu.shape[0] - 1, KVH * NS, math.ceil(most / bq))](
        q, kv_cache, block_table, masks, cu, start,
        o1 if has_prefix else out, lse1 if has_prefix else masks,
        out, scale,
        block_table.stride(0), kv_cache.stride(0), kv_cache.stride(1), kv_cache.stride(2),
        q.stride(0), q.stride(1), out.stride(0), out.stride(1),
        lse1.stride(0) if has_prefix else 0,
        GQ=GQ, GS=GS, NS=NS, D=D, BS=BS, BQ=bq, BK=bk, NB=NB, NW=masks.shape[1],
        HAS_PREFIX=has_prefix, IEEE=ieee, num_warps=num_warps,
    )
    return out


@triton.jit
def _dfs_compact_paged_v2_kernel(
    q, kv, bt, depths, anc_table, cu, start, o1, lse1, out, scale,
    bt_stride, kv_b, kv_h, kv_n, q_t, q_h, o_t, o_h, lse_h,
    MAX_GROUPS, MAX_ANC: tl.constexpr,
    GQ: tl.constexpr, GS: tl.constexpr, NS: tl.constexpr, D: tl.constexpr,
    BS: tl.constexpr, BQ: tl.constexpr, HAS_PREFIX: tl.constexpr, IEEE: tl.constexpr,
):
    r = tl.program_id(0); gs = tl.program_id(1); g = gs // NS; sub = gs % NS; b_idx = tl.program_id(2)
    c0 = tl.load(cu + r); n = tl.load(cu + r + 1) - c0; s0 = tl.load(start + r)
    s = b_idx * BQ
    if s >= n:
        return
    R: tl.constexpr = BQ * GS; row = tl.arange(0, R)
    qi_local = row // GS; jh = sub * GS + (row % GS); h = g * GQ + jh
    i = s + qi_local; live = (i < n) & (jh < GQ); t = c0 + i

    qi_g = tl.arange(0, BQ)
    i_g = s + qi_g
    l_g = i_g < n
    d_grp = tl.load(depths + c0 + i_g, mask=l_g, other=0)
    ii = qi_g[:, None]; jj = qi_g[None, :]
    a_grp = tl.min(tl.where((jj <= ii) & l_g[None, :], d_grp[None, :], 2147483647), axis=1)
    next_le = tl.min(tl.where((jj > ii) & (d_grp[None, :] <= d_grp[:, None]) & l_g[None, :], jj, BQ), axis=1)
    a_row = tl.sum(tl.where(qi_local[:, None] == qi_g[None, :], a_grp[None, :], 0), axis=1)
    d_s = tl.load(depths + c0 + s)

    d_offs = tl.arange(0, D)
    qt = tl.load(q + t[:, None] * q_t + h[:, None] * q_h + d_offs[None, :], mask=live[:, None], other=0.0)
    col = tl.arange(0, 32)
    is_anc = col < d_s
    in_idx = col - d_s
    is_in = (col >= d_s) & (in_idx < BQ) & ((s + in_idx) < n)
    anc_base = anc_table + (r * MAX_GROUPS + b_idx) * MAX_ANC
    anc_local = tl.load(anc_base + tl.where(is_anc, col, 0), mask=is_anc, other=0)
    k_local = tl.where(is_anc, anc_local, s + tl.maximum(in_idx, 0))
    k_ok = is_anc | is_in
    k_p = s0 + k_local
    k_off = tl.load(bt + r * bt_stride + k_p // BS, mask=k_ok, other=0).to(tl.int64) * kv_b + g * kv_h + (k_p % BS) * kv_n
    kt = tl.load(kv + k_off[:, None] + d_offs[None, :], mask=k_ok[:, None], other=0.0)
    prec: tl.constexpr = "ieee" if IEEE else "tf32"
    sc = tl.dot(qt, tl.trans(kt), input_precision=prec) * scale
    in_clamped = tl.maximum(tl.minimum(in_idx, BQ - 1), 0)
    nl_col = tl.sum(tl.where(in_clamped[:, None] == qi_g[None, :], next_le[None, :], 0), axis=1)
    vis = live[:, None] & ((is_anc[None, :] & (col[None, :] < a_row[:, None])) | (is_in[None, :] & (in_idx[None, :] <= qi_local[:, None]) & (qi_local[:, None] < nl_col[None, :])))
    sc = tl.where(vis, sc, -float("inf"))
    m = tl.max(sc, axis=1)
    w = tl.where(vis, tl.exp(sc - m[:, None]), 0.0)
    l = tl.sum(w, axis=1)
    vt = tl.load(kv + k_off[:, None] + D + d_offs[None, :], mask=k_ok[:, None], other=0.0)
    acc = tl.dot(w.to(vt.dtype), vt, input_precision=prec)
    inv_l = 1.0 / tl.where(live & (l > 0), l, 1.0)
    if HAS_PREFIX:
        l1 = tl.load(lse1 + h * lse_h + t, mask=live, other=-1e30)
        l2 = m + tl.log(tl.where(live & (l > 0), l, 1.0))
        mx = tl.maximum(l1, l2)
        a1 = tl.exp(l1 - mx); a2 = tl.exp(l2 - mx)
        x1 = tl.load(o1 + t[:, None] * o_t + h[:, None] * o_h + d_offs[None, :], mask=live[:, None], other=0.0).to(tl.float32)
        res = (x1 * a1[:, None] + (acc * inv_l[:, None]) * a2[:, None]) / tl.where(live, a1 + a2, 1.0)[:, None]
        tl.store(out + t[:, None] * o_t + h[:, None] * o_h + d_offs[None, :], res.to(out.dtype.element_ty), mask=live[:, None])
    else:
        tl.store(out + t[:, None] * o_t + h[:, None] * o_h + d_offs[None, :], (acc * inv_l[:, None]).to(out.dtype.element_ty), mask=live[:, None])


def dfs_compact_paged_v2(
    q, kv_cache, block_table, depths, anc_table, cu, start, out, scale, most,
    *, o1=None, lse1=None, bq=16, max_gs=4, num_warps=4,
):
    T, H, D = q.shape
    _, KVH, BS, _ = kv_cache.shape
    GQ = H // KVH
    GS = min(triton.next_power_of_2(GQ), max_gs)
    NS = math.ceil(GQ / GS)
    has_prefix = o1 is not None and lse1 is not None
    ieee = q.dtype == torch.float32
    _dfs_compact_paged_v2_kernel[(cu.shape[0] - 1, KVH * NS, math.ceil(most / bq))](
        q, kv_cache, block_table, depths, anc_table, cu, start,
        o1 if has_prefix else out, lse1 if has_prefix else depths, out, scale,
        block_table.stride(0), kv_cache.stride(0), kv_cache.stride(1), kv_cache.stride(2),
        q.stride(0), q.stride(1), out.stride(0), out.stride(1),
        lse1.stride(0) if has_prefix else 0,
        MAX_GROUPS=anc_table.shape[1], MAX_ANC=anc_table.shape[2],
        GQ=GQ, GS=GS, NS=NS, D=D, BS=BS, BQ=bq, HAS_PREFIX=has_prefix, IEEE=ieee, num_warps=num_warps,
    )
    return out


# ---------------------------------------------------------------------------
# 7. Generalized Arbitrary-Depth Builders (Step 4 Operating-Regime Sweep)
#    Supports arbitrary depth <= 32, D in {32, 64, 128}, GQA in {1, 4, 8}.
# ---------------------------------------------------------------------------

def build_anc_table_general_gpu(
    parents_2d: torch.Tensor,  # [B, N] int32 contiguous (root=0)
    depths_2d: torch.Tensor,   # [B, N] int32 contiguous
    *,
    bq: int = 16,
    max_anc: int | None = None,
) -> torch.Tensor:
    """Vectorized GPU strict-ancestor table `[B, G, max_anc]` for arbitrary DFS depth.

    Row `(b, g)` holds strict ancestors of group start `s = g * bq` ordered root (depth 0)
    to immediate parent (depth `d_s - 1`).
    """
    B, N = parents_2d.shape
    device = parents_2d.device
    G = math.ceil(N / bq)
    s_idx = torch.arange(G, device=device, dtype=torch.long) * bq
    ds = depths_2d[:, s_idx].contiguous()  # [B, G]
    ma = int(ds.max().item()) if max_anc is None else int(max_anc)
    ma = max(1, ma)
    out = torch.zeros((B, G, ma), dtype=torch.int32, device=device)
    # Walk backwards from Immediate parent (slot ds - 1) down to root (slot 0)
    cur = parents_2d[:, s_idx].contiguous()  # [B, G]
    for step in range(ma):
        pos = ds - 1 - step  # valid where pos >= 0
        valid = pos >= 0
        if not bool(valid.any()):
            break
        pos_c = pos.clamp(min=0).long().unsqueeze(-1)
        cur_v = torch.where(valid, cur, torch.zeros_like(cur)).unsqueeze(-1)
        out.scatter_(2, pos_c, torch.where(valid.unsqueeze(-1), cur_v, out.gather(2, pos_c)))
        cur = parents_2d.gather(1, cur.long())
    return out.contiguous()


def build_orig_qattn_meta_general_gpu(
    parents_2d: torch.Tensor,  # [B, N] int32
    depths_2d: torch.Tensor,   # [B, N] int32
    *,
    bq: int = 16,
    gh: int = 1,
    uncompacted_control: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, int, bool, int]:
    """Generalized sorted ancestor-key union builder for arbitrary tree depth.

    Returns `(keys [B, G, BK], bits [B, G, BK] int64, lens [B, G] int32, bk, overflow, max_u)`.
    """
    assert bq * gh <= 64, "int64 visibility bitmap requires BQ * GH <= 64"
    B, N = parents_2d.shape
    device = parents_2d.device
    G = math.ceil(N / bq)
    max_d = int(depths_2d.max().item())
    n_anc = max_d + 1

    # Walk parents iteratively: anc_all [B, N, n_anc]
    anc_cols = [torch.arange(N, device=device, dtype=torch.int32).unsqueeze(0).expand(B, -1).contiguous()]
    cur = parents_2d.contiguous()
    for _ in range(max_d):
        anc_cols.append(cur)
        cur = parents_2d.gather(1, cur.long())
    anc_all = torch.stack(anc_cols, dim=-1)  # [B, N, n_anc]

    if uncompacted_control:
        bk = max(16, triton.next_power_of_2(N))
        keys = torch.arange(bk, device=device, dtype=torch.int32).clamp_max(N - 1).view(1, 1, bk).expand(B, G, bk).contiguous()
        bits = torch.zeros((B, G, bk), dtype=torch.int64, device=device)
        lens = torch.full((B, G), N, dtype=torch.int32, device=device)
        b_ar = torch.arange(B, device=device).view(B, 1).expand(B, N)
        p0 = anc_cols[0]
        g_ar = (p0 // bq).long()
        bit_val = torch.ones((), dtype=torch.int64, device=device) << (p0 % bq).long()
        seen_prev = None
        for d_i in range(n_anc):
            a_i = anc_cols[d_i]
            valid = torch.ones_like(a_i, dtype=torch.bool) if d_i == 0 else (a_i != anc_cols[d_i - 1])
            bits.index_put_((b_ar[valid], g_ar[valid], a_i[valid].long()), bit_val[valid], accumulate=True)
        if gh > 1:
            bits = bits * sum(1 << (h * bq) for h in range(gh))
        return keys, bits, lens, bk, False, N

    # Pad N to G * bq
    n_pad = G * bq
    if n_pad > N:
        pad = torch.zeros((B, n_pad - N, n_anc), dtype=torch.int32, device=device)
        anc_grp = torch.cat([anc_all, pad], dim=1).view(B, G, bq, n_anc)
    else:
        anc_grp = anc_all.view(B, G, bq, n_anc)

    flat_anc = anc_grp.reshape(B, G, bq * n_anc)
    sorted_anc, _ = torch.sort(flat_anc, dim=-1)
    is_new = torch.ones_like(sorted_anc, dtype=torch.bool)
    is_new[:, :, 1:] = sorted_anc[:, :, 1:] != sorted_anc[:, :, :-1]
    lens = is_new.sum(dim=-1, dtype=torch.int32)
    max_u = int(lens.max().item())
    overflow = max_u > 128
    bk = max(16, triton.next_power_of_2(max_u))
    rank = torch.cumsum(is_new.to(torch.int32), dim=-1) - 1
    keys = torch.zeros((B, G, bk), dtype=torch.int32, device=device)
    bg_b = torch.arange(B, device=device).view(B, 1, 1).expand_as(sorted_anc)
    bg_g = torch.arange(G, device=device).view(1, G, 1).expand_as(sorted_anc)
    keys[bg_b[is_new], bg_g[is_new], rank[is_new].long()] = sorted_anc[is_new]

    # Build exact visibility bitmap chunked over bq to keep temp memory tiny!
    one64 = torch.ones((), dtype=torch.int64, device=device)
    bits = torch.zeros((B, G, bk), dtype=torch.int64, device=device)
    # Use membership via torch.searchsorted on sorted keys [B, G, bk] (O(bq * n_anc * log bk), zero O(bq*n_anc*bk) tensor!)
    # Wait: unused tail slots in `keys` are 0; clamp keys valid range using rank < lens!
    k_valid_mask = torch.arange(bk, device=device).view(1, 1, bk) < lens.unsqueeze(-1)
    keys_for_ss = torch.where(k_valid_mask, keys, torch.full_like(keys, N + 1))
    for r_q in range(bq):
        q_anc = anc_grp[:, :, r_q, :].contiguous()  # [B, G, n_anc]
        # Mask duplicates (root repeats after depth)
        q_ok = torch.ones_like(q_anc, dtype=torch.bool)
        if n_anc > 1:
            q_ok[:, :, 1:] = q_anc[:, :, 1:] != q_anc[:, :, :-1]
        pos = torch.searchsorted(keys_for_ss, q_anc).clamp(max=bk - 1).long()
        bit_q = one64 << r_q
        bits.scatter_add_(2, pos, torch.where(q_ok, bit_q, torch.zeros_like(bit_q)))
    # Clear any duplicates if two distinct q_anc map cleanly (scatter_ with OR per r_q needs unique positions — q_ok ensures uniqueness!)
    if gh > 1:
        bits = bits * sum(1 << (h * bq) for h in range(gh))
    return keys.contiguous(), bits.contiguous(), lens.contiguous(), bk, overflow, max_u
