"""Optimized QAttention v3 kernel family (`src/journal_v2/kernels_v3.py`).

Unifies all three ancestor-sparse implementations with:
  - Arbitrary head dimension `D in {16, 32, 64, 80, 96, 128, 160, 192, 256, 512}` (`D_PAD` masking)
  - Full `P = 0` support & variable `pref_lens`
  - IEEE-754 FP32 (`input_precision="ieee"`), FP16, and BF16
  - GQA head-group packing (`GH`) sharing KV tile loads across query heads
  - Fused & split prefix modes across ALL three families:
      1. `orig_qattn_v3`   : bounded bitmap-key compaction (NEW fused mode + GH packing!)
      2. `dfs_compact_v3`  : DFS ancestor-table compaction (spill-eliminated single/fused/split + tiled anc!)
      3. `grouped_walk_v3` : zero-metadata parent walk (GH packing + unrolled fast path for d <= 4!)
  - `prefix_lse_v3`        : generalized prefix LSE kernel (`D_PAD`, GQA, `P=0..32768`)

Preserves `src/pragmatic/kernels/qattention_sidecar.py` untouched as the reference.
"""
from __future__ import annotations

import math

import torch
import triton
import triton.language as tl


def _next_pow2(x: int) -> int:
    return 1 << (max(1, x) - 1).bit_length()


def choose_gh(hq: int, hkv: int, bq: int, d_pad: int, ieee: bool, *, allow_gqa_pack: bool = True) -> int:
    if not allow_gqa_pack:
        return 1
    gqa = hq // hkv
    if gqa <= 1 or d_pad >= 256:
        return 1
    if ieee and d_pad >= 128:
        return 1
    max_gh = min(4, 64 // bq)
    gh = 1
    for cand in (4, 2):
        if cand <= max_gh and (gqa % cand == 0):
            gh = cand
            break
    return gh


def _choose_bk_pref(d_pad: int, ieee: bool, requested: int = 64) -> tuple[int, int, int]:
    """Return `(bk_pref, num_warps, num_stages)` respecting Ada 101 KB & H100 232 KB SMEM."""
    if d_pad >= 512:
        return (16 if ieee else 32), 8, 1
    if d_pad >= 256:
        return (16 if ieee else 32), (8 if ieee else 4), 1
    if d_pad >= 128:
        return (32 if ieee else min(requested, 64)), 4, (1 if ieee else 2)
    return min(requested, 64), 4, 2


# ---------------------------------------------------------------------------
# 0. Generalized Prefix LSE Kernel (`D_PAD`, GQA, P>=0, IEEE/FP16/BF16)
# ---------------------------------------------------------------------------

@triton.jit
def _prefix_lse_v3_kernel(
    q, k_pref, v_pref, o1, lse1, scale, pref_len_ptr,
    q_b, q_n, q_h, kp_b, kp_h, kp_s, vp_b, vp_h, vp_s,
    o1_b, o1_n, o1_h, lse_b, lse_n,
    N_MAX, HQ: tl.constexpr, HKV: tl.constexpr,
    D: tl.constexpr, D_PAD: tl.constexpr, HAS_D_MASK: tl.constexpr,
    BQ: tl.constexpr, BK: tl.constexpr, IEEE: tl.constexpr,
):
    b = tl.program_id(0)
    h = tl.program_id(1)
    g = tl.program_id(2)
    kv_h = h // (HQ // HKV)
    i = g * BQ + tl.arange(0, BQ)
    live = i < N_MAX
    d_offs = tl.arange(0, D_PAD)
    d_ok = d_offs < D

    p_len = tl.load(pref_len_ptr + b)
    if p_len <= 0:
        if HAS_D_MASK:
            tl.store(o1 + b * o1_b + i[:, None] * o1_n + h * o1_h + d_offs[None, :], tl.zeros((BQ, D_PAD), dtype=o1.dtype.element_ty), mask=live[:, None] & d_ok[None, :])
        else:
            tl.store(o1 + b * o1_b + i[:, None] * o1_n + h * o1_h + d_offs[None, :], tl.zeros((BQ, D_PAD), dtype=o1.dtype.element_ty), mask=live[:, None])
        tl.store(lse1 + b * lse_b + i * lse_n + h, tl.full((BQ,), -1e30, tl.float32), mask=live)
        return

    if HAS_D_MASK:
        qt = tl.load(q + b * q_b + i[:, None] * q_n + h * q_h + d_offs[None, :], mask=live[:, None] & d_ok[None, :], other=0.0)
    else:
        qt = tl.load(q + b * q_b + i[:, None] * q_n + h * q_h + d_offs[None, :], mask=live[:, None], other=0.0)

    m = tl.full((BQ,), -1e30, tl.float32)
    l = tl.zeros((BQ,), tl.float32)
    acc = tl.zeros((BQ, D_PAD), tl.float32)
    prec: tl.constexpr = "ieee" if IEEE else "tf32"

    for k0 in range(0, p_len, BK):
        p = k0 + tl.arange(0, BK)
        ok = p < p_len
        if HAS_D_MASK:
            kt = tl.load(k_pref + b * kp_b + kv_h * kp_h + p[:, None] * kp_s + d_offs[None, :], mask=ok[:, None] & d_ok[None, :], other=0.0)
            vt = tl.load(v_pref + b * vp_b + kv_h * vp_h + p[:, None] * vp_s + d_offs[None, :], mask=ok[:, None] & d_ok[None, :], other=0.0)
        else:
            kt = tl.load(k_pref + b * kp_b + kv_h * kp_h + p[:, None] * kp_s + d_offs[None, :], mask=ok[:, None], other=0.0)
            vt = tl.load(v_pref + b * vp_b + kv_h * vp_h + p[:, None] * vp_s + d_offs[None, :], mask=ok[:, None], other=0.0)
        sc = tl.dot(qt, tl.trans(kt), input_precision=prec) * scale
        vis = live[:, None] & ok[None, :]
        sc = tl.where(vis, sc, -float("inf"))
        mn = tl.maximum(m, tl.max(sc, 1))
        a = tl.where(m > -1e29, tl.exp(m - mn), 0.0)
        w = tl.where(vis, tl.exp(sc - mn[:, None]), 0.0)
        acc = acc * a[:, None] + tl.dot(w.to(vt.dtype), vt, input_precision=prec)
        l = l * a + tl.sum(w, 1)
        m = mn

    inv_l = 1.0 / tl.where(live & (l > 0), l, 1.0)
    res = (acc * inv_l[:, None]).to(o1.dtype.element_ty)
    if HAS_D_MASK:
        tl.store(o1 + b * o1_b + i[:, None] * o1_n + h * o1_h + d_offs[None, :], res, mask=live[:, None] & d_ok[None, :])
    else:
        tl.store(o1 + b * o1_b + i[:, None] * o1_n + h * o1_h + d_offs[None, :], res, mask=live[:, None])
    lse_val = tl.where(live & (l > 0), m + tl.log(tl.where(l > 0, l, 1.0)), -1e30)
    tl.store(lse1 + b * lse_b + i * lse_n + h, lse_val, mask=live)


def prefix_lse_v3(
    q: torch.Tensor, k_pref: torch.Tensor, v_pref: torch.Tensor,
    o1: torch.Tensor, lse1: torch.Tensor, scale: float,
    *, bq: int = 16, bk: int = 64, pref_lens: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    B, N, HQ, D = q.shape
    HKV = k_pref.shape[1]
    P = k_pref.shape[2]
    d_pad = max(16, _next_pow2(D))
    ieee = q.dtype == torch.float32
    bk_eff, nw, ns = _choose_bk_pref(d_pad, ieee, bk)
    pl_t = pref_lens if pref_lens is not None else torch.full((B,), P, dtype=torch.int32, device=q.device)
    _prefix_lse_v3_kernel[(B, HQ, math.ceil(N / bq))](
        q, k_pref, v_pref, o1, lse1, scale, pl_t,
        q.stride(0), q.stride(1), q.stride(2),
        k_pref.stride(0), k_pref.stride(1), k_pref.stride(2),
        v_pref.stride(0), v_pref.stride(1), v_pref.stride(2),
        o1.stride(0), o1.stride(1), o1.stride(2),
        lse1.stride(0), lse1.stride(1),
        N, HQ=HQ, HKV=HKV, D=D, D_PAD=d_pad, HAS_D_MASK=(D != d_pad),
        BQ=bq, BK=bk_eff, IEEE=ieee, num_warps=nw, num_stages=ns,
    )
    return o1, lse1


# ---------------------------------------------------------------------------
# 1. Optimized Bounded Bitmap-Compacted QAttention v3 (Fused OR Split + GH!)
# ---------------------------------------------------------------------------

@triton.jit
def _orig_qattn_v3_kernel(
    q, k_pref, v_pref, k_tree, v_tree, keys, bits, lens, o1, lse1, out, scale, pref_len_ptr,
    q_b, q_n, q_h, kp_b, kp_h, kp_s, vp_b, vp_h, vp_s,
    kt_b, kt_n, kt_h, vt_b, vt_n, vt_h,
    o1_b, o1_n, o1_h, lse_b, lse_n, o_b, o_n, o_h,
    N_MAX, G_MAX, BK_STRIDE,
    HQ: tl.constexpr, HKV: tl.constexpr,
    D: tl.constexpr, D_PAD: tl.constexpr, HAS_D_MASK: tl.constexpr,
    GH: tl.constexpr, BQ: tl.constexpr, BK: tl.constexpr, BK_PREF: tl.constexpr,
    FUSED_PREF: tl.constexpr, IEEE: tl.constexpr,
):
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
    d_offs = tl.arange(0, D_PAD)
    d_ok = d_offs < D

    if HAS_D_MASK:
        qt = tl.load(q + b * q_b + qloc[:, None] * q_n + h[:, None] * q_h + d_offs[None, :], mask=live[:, None] & d_ok[None, :], other=0.0)
    else:
        qt = tl.load(q + b * q_b + qloc[:, None] * q_n + h[:, None] * q_h + d_offs[None, :], mask=live[:, None], other=0.0)

    m = tl.full((GH * BQ,), -1e30, tl.float32)
    l = tl.zeros((GH * BQ,), tl.float32)
    acc = tl.zeros((GH * BQ, D_PAD), tl.float32)
    prec: tl.constexpr = "ieee" if IEEE else "tf32"

    if FUSED_PREF:
        p_len = tl.load(pref_len_ptr + b)
        for k0 in range(0, p_len, BK_PREF):
            p = k0 + tl.arange(0, BK_PREF)
            ok = p < p_len
            if HAS_D_MASK:
                kp = tl.load(k_pref + b * kp_b + kv_h * kp_h + p[:, None] * kp_s + d_offs[None, :], mask=ok[:, None] & d_ok[None, :], other=0.0)
                vp = tl.load(v_pref + b * vp_b + kv_h * vp_h + p[:, None] * vp_s + d_offs[None, :], mask=ok[:, None] & d_ok[None, :], other=0.0)
            else:
                kp = tl.load(k_pref + b * kp_b + kv_h * kp_h + p[:, None] * kp_s + d_offs[None, :], mask=ok[:, None], other=0.0)
                vp = tl.load(v_pref + b * vp_b + kv_h * vp_h + p[:, None] * vp_s + d_offs[None, :], mask=ok[:, None], other=0.0)
            sc = tl.dot(qt, tl.trans(kp), input_precision=prec) * scale
            vis = live[:, None] & ok[None, :]
            sc = tl.where(vis, sc, -float("inf"))
            mn = tl.maximum(m, tl.max(sc, 1))
            a = tl.where(m > -1e29, tl.exp(m - mn), 0.0)
            w = tl.where(vis, tl.exp(sc - mn[:, None]), 0.0)
            acc = acc * a[:, None] + tl.dot(w.to(vp.dtype), vp, input_precision=prec)
            l = l * a + tl.sum(w, 1)
            m = mn

    length = tl.load(lens + b * G_MAX + g)
    one = tl.full((), 1, tl.int64)
    k_base = (b * G_MAX + g) * BK_STRIDE
    for k0 in range(0, length, BK):
        col = k0 + tl.arange(0, BK)
        k_ok = col < length
        kloc = tl.load(keys + k_base + col, mask=k_ok, other=0)
        bword = tl.load(bits + k_base + col, mask=k_ok, other=0)
        if HAS_D_MASK:
            kt = tl.load(k_tree + b * kt_b + kloc[:, None] * kt_n + kv_h * kt_h + d_offs[None, :], mask=k_ok[:, None] & d_ok[None, :], other=0.0)
            vt = tl.load(v_tree + b * vt_b + kloc[:, None] * vt_n + kv_h * vt_h + d_offs[None, :], mask=k_ok[:, None] & d_ok[None, :], other=0.0)
        else:
            kt = tl.load(k_tree + b * kt_b + kloc[:, None] * kt_n + kv_h * kt_h + d_offs[None, :], mask=k_ok[:, None], other=0.0)
            vt = tl.load(v_tree + b * vt_b + kloc[:, None] * vt_n + kv_h * vt_h + d_offs[None, :], mask=k_ok[:, None], other=0.0)
        sc = tl.dot(qt, tl.trans(kt), input_precision=prec) * scale
        vis = live[:, None] & k_ok[None, :] & (((one << row[:, None]) & bword[None, :]) != 0)
        sc = tl.where(vis, sc, -float("inf"))
        mn = tl.maximum(m, tl.max(sc, 1))
        a = tl.where(m > -1e29, tl.exp(m - mn), 0.0)
        w = tl.where(vis, tl.exp(sc - mn[:, None]), 0.0)
        acc = acc * a[:, None] + tl.dot(w.to(vt.dtype), vt, input_precision=prec)
        l = l * a + tl.sum(w, 1)
        m = mn

    inv_l = 1.0 / tl.where(live & (l > 0), l, 1.0)
    if not FUSED_PREF:
        l1 = tl.load(lse1 + b * lse_b + qloc * lse_n + h, mask=live, other=-1e30)
        l2 = tl.where(live & (l > 0), m + tl.log(tl.where(l > 0, l, 1.0)), -1e30)
        mx = tl.maximum(l1, l2)
        a1 = tl.where(l1 > -1e29, tl.exp(l1 - mx), 0.0)
        a2 = tl.where(l2 > -1e29, tl.exp(l2 - mx), 0.0)
        if HAS_D_MASK:
            x1 = tl.load(o1 + b * o1_b + qloc[:, None] * o1_n + h[:, None] * o1_h + d_offs[None, :], mask=live[:, None] & d_ok[None, :], other=0.0).to(tl.float32)
        else:
            x1 = tl.load(o1 + b * o1_b + qloc[:, None] * o1_n + h[:, None] * o1_h + d_offs[None, :], mask=live[:, None], other=0.0).to(tl.float32)
        res = (x1 * a1[:, None] + (acc * inv_l[:, None]) * a2[:, None]) / tl.where(live & ((a1 + a2) > 0), a1 + a2, 1.0)[:, None]
    else:
        res = acc * inv_l[:, None]
    if HAS_D_MASK:
        tl.store(out + b * o_b + qloc[:, None] * o_n + h[:, None] * o_h + d_offs[None, :], res.to(out.dtype.element_ty), mask=live[:, None] & d_ok[None, :])
    else:
        tl.store(out + b * o_b + qloc[:, None] * o_n + h[:, None] * o_h + d_offs[None, :], res.to(out.dtype.element_ty), mask=live[:, None])


def orig_qattn_v3(
    q: torch.Tensor, k_pref: torch.Tensor, v_pref: torch.Tensor,
    k_tree: torch.Tensor, v_tree: torch.Tensor,
    keys: torch.Tensor, bits: torch.Tensor, lens: torch.Tensor,
    out: torch.Tensor, scale: float,
    *,
    fused_prefix: bool = True,
    o1: torch.Tensor | None = None,
    lse1: torch.Tensor | None = None,
    bq: int = 16, gh: int | None = None, bk: int = 32, bk_pref: int = 64,
    pref_lens: torch.Tensor | None = None,
    allow_gqa_pack: bool = True,
) -> torch.Tensor:
    B, N, HQ, D = q.shape
    HKV = k_tree.shape[2]
    P = k_pref.shape[2]
    G = keys.shape[1]
    d_pad = max(16, _next_pow2(D))
    ieee = q.dtype == torch.float32
    gh_eff = gh if gh is not None else choose_gh(HQ, HKV, bq, d_pad, ieee, allow_gqa_pack=allow_gqa_pack)
    bk_pref_eff, nw, ns = _choose_bk_pref(d_pad, ieee, bk_pref)
    if gh_eff * bq >= 64 and d_pad >= 128:
        nw = 8
        ns = 1
    bk_stride = keys.shape[2]
    bk_tile = min(bk, bk_stride)
    bk_tile = max(16, min(bk_tile, bk_pref_eff))
    if d_pad <= 32 and fused_prefix:
        bk_tile = 32
        ns = 1
    if not fused_prefix and (o1 is None or lse1 is None):
        o1 = torch.empty_like(q)
        lse1 = torch.empty((B, N, HQ), dtype=torch.float32, device=q.device)
        prefix_lse_v3(q, k_pref, v_pref, o1, lse1, scale, bq=bq, bk=bk_pref, pref_lens=pref_lens)
    do1 = o1 if (not fused_prefix and o1 is not None) else out
    dl1 = lse1 if (not fused_prefix and lse1 is not None) else lens
    pl_t = pref_lens if pref_lens is not None else torch.full((B,), P, dtype=torch.int32, device=q.device)
    _orig_qattn_v3_kernel[(B, HQ // gh_eff, G)](
        q, k_pref, v_pref, k_tree, v_tree, keys, bits, lens, do1, dl1, out, scale, pl_t,
        q.stride(0), q.stride(1), q.stride(2),
        k_pref.stride(0), k_pref.stride(1), k_pref.stride(2),
        v_pref.stride(0), v_pref.stride(1), v_pref.stride(2),
        k_tree.stride(0), k_tree.stride(1), k_tree.stride(2),
        v_tree.stride(0), v_tree.stride(1), v_tree.stride(2),
        do1.stride(0), do1.stride(1), do1.stride(2),
        dl1.stride(0), dl1.stride(1) if not fused_prefix else 0,
        out.stride(0), out.stride(1), out.stride(2),
        N, G_MAX=G, BK_STRIDE=bk_stride,
        HQ=HQ, HKV=HKV, D=D, D_PAD=d_pad, HAS_D_MASK=(D != d_pad),
        GH=gh_eff, BQ=bq, BK=bk_tile, BK_PREF=bk_pref_eff,
        FUSED_PREF=fused_prefix, IEEE=ieee, num_warps=nw, num_stages=ns,
    )
    return out


# ---------------------------------------------------------------------------
# 2. Spill-Eliminated DFS-Compact v3 (Sequential Tiles + Tiled Ancestors + GH!)
# ---------------------------------------------------------------------------

@triton.jit
def _dfs_compact_v3_kernel(
    q, k_pref, v_pref, k_tree, v_tree, depths, anc_table, o1, lse1, out, scale, pref_len_ptr,
    q_b, q_n, q_h, kp_b, kp_h, kp_s, vp_b, vp_h, vp_s,
    kt_b, kt_n, kt_h, vt_b, vt_n, vt_h,
    o1_b, o1_n, o1_h, lse_b, lse_n, o_b, o_n, o_h,
    N_MAX, G_MAX, MAX_ANC: tl.constexpr,
    HQ: tl.constexpr, HKV: tl.constexpr,
    D: tl.constexpr, D_PAD: tl.constexpr, HAS_D_MASK: tl.constexpr,
    GH: tl.constexpr, BQ: tl.constexpr, BK_PREF: tl.constexpr, BK_ANC: tl.constexpr,
    FUSED_PREF: tl.constexpr, TILED_ANC: tl.constexpr, IEEE: tl.constexpr,
):
    """Eliminates V2 `dfs_single`'s 255-reg / 48-50-spill bottleneck by never holding
    prefix KV and tree KV live simultaneously, dropping the [128,16] nl_col broadcast,
    and optionally block-tiling strict ancestors via `tl.dot` when MAX_ANC >= 8."""
    b = tl.program_id(0)
    hg = tl.program_id(1)
    g = tl.program_id(2)
    head_base = hg * GH
    kv_h = head_base // (HQ // HKV)
    s = g * BQ

    # Query-row indices [GH * BQ]
    row = tl.arange(0, GH * BQ)
    qrow = row % BQ
    h = head_base + row // BQ
    qloc = s + qrow
    live = qloc < N_MAX
    d_offs = tl.arange(0, D_PAD)
    d_ok = d_offs < D

    # Compute DFS preorder bounds on the BQ local positions (shared across all GH heads!)
    j_col = tl.arange(0, BQ)
    k_loc = s + j_col
    k_ok = k_loc < N_MAX
    d_grp = tl.load(depths + b * N_MAX + k_loc, mask=k_ok, other=0)
    d_r = tl.load(depths + b * N_MAX + qloc, mask=live, other=0)
    d_s = tl.load(depths + b * N_MAX + s, mask=(s < N_MAX), other=0)
    # a_i = min_{j <= qrow} d[s + j]
    a_r = tl.min(tl.where((j_col[None, :] <= qrow[:, None]) & k_ok[None, :], d_grp[None, :], 2147483647), axis=1)
    # next_le[j] = min { r > j : d[s + r] <= d[s + j] } (or BQ if none)
    # Key j is visible to query r iff j <= r < next_le[j]!
    le_jj = (j_col[None, :] > j_col[:, None]) & (d_grp[None, :] <= d_grp[:, None]) & k_ok[None, :]
    next_le_j = tl.min(tl.where(le_jj, j_col[None, :], BQ), axis=1)  # [BQ]
    # Broadcast next_le_j indexed by qrow? Easier: compute vis_in directly using row/col compare:
    # For row r (qrow[r]) and col j (j_col[j]): j <= qrow[r] < next_le_j[j]
    vis_in = live[:, None] & k_ok[None, :] & (j_col[None, :] <= qrow[:, None]) & (qrow[:, None] < next_le_j[None, :])

    if HAS_D_MASK:
        qt = tl.load(q + b * q_b + qloc[:, None] * q_n + h[:, None] * q_h + d_offs[None, :], mask=live[:, None] & d_ok[None, :], other=0.0)
    else:
        qt = tl.load(q + b * q_b + qloc[:, None] * q_n + h[:, None] * q_h + d_offs[None, :], mask=live[:, None], other=0.0)

    m = tl.full((GH * BQ,), -1e30, tl.float32)
    l = tl.zeros((GH * BQ,), tl.float32)
    acc = tl.zeros((GH * BQ, D_PAD), tl.float32)
    prec: tl.constexpr = "ieee" if IEEE else "tf32"

    # Stage 1: Optional fused prefix scan (never co-live with tree KV!)
    if FUSED_PREF:
        p_len = tl.load(pref_len_ptr + b)
        for k0 in range(0, p_len, BK_PREF):
            p = k0 + tl.arange(0, BK_PREF)
            ok = p < p_len
            if HAS_D_MASK:
                kp = tl.load(k_pref + b * kp_b + kv_h * kp_h + p[:, None] * kp_s + d_offs[None, :], mask=ok[:, None] & d_ok[None, :], other=0.0)
                vp = tl.load(v_pref + b * vp_b + kv_h * vp_h + p[:, None] * vp_s + d_offs[None, :], mask=ok[:, None] & d_ok[None, :], other=0.0)
            else:
                kp = tl.load(k_pref + b * kp_b + kv_h * kp_h + p[:, None] * kp_s + d_offs[None, :], mask=ok[:, None], other=0.0)
                vp = tl.load(v_pref + b * vp_b + kv_h * vp_h + p[:, None] * vp_s + d_offs[None, :], mask=ok[:, None], other=0.0)
            sc = tl.dot(qt, tl.trans(kp), input_precision=prec) * scale
            vis = live[:, None] & ok[None, :]
            sc = tl.where(vis, sc, -float("inf"))
            mn = tl.maximum(m, tl.max(sc, 1))
            a = tl.where(m > -1e29, tl.exp(m - mn), 0.0)
            w = tl.where(vis, tl.exp(sc - mn[:, None]), 0.0)
            acc = acc * a[:, None] + tl.dot(w.to(vp.dtype), vp, input_precision=prec)
            l = l * a + tl.sum(w, 1)
            m = mn

    # Stage 2: In-group consecutive DFS keys [s .. s + BQ - 1]
    if HAS_D_MASK:
        kt_in = tl.load(k_tree + b * kt_b + k_loc[:, None] * kt_n + kv_h * kt_h + d_offs[None, :], mask=k_ok[:, None] & d_ok[None, :], other=0.0)
        vt_in = tl.load(v_tree + b * vt_b + k_loc[:, None] * vt_n + kv_h * vt_h + d_offs[None, :], mask=k_ok[:, None] & d_ok[None, :], other=0.0)
    else:
        kt_in = tl.load(k_tree + b * kt_b + k_loc[:, None] * kt_n + kv_h * kt_h + d_offs[None, :], mask=k_ok[:, None], other=0.0)
        vt_in = tl.load(v_tree + b * vt_b + k_loc[:, None] * vt_n + kv_h * vt_h + d_offs[None, :], mask=k_ok[:, None], other=0.0)
    sc_in = tl.dot(qt, tl.trans(kt_in), input_precision=prec) * scale
    sc_in = tl.where(vis_in, sc_in, -float("inf"))
    mn = tl.maximum(m, tl.max(sc_in, 1))
    a = tl.where(m > -1e29, tl.exp(m - mn), 0.0)
    w = tl.where(vis_in, tl.exp(sc_in - mn[:, None]), 0.0)
    acc = acc * a[:, None] + tl.dot(w.to(vt_in.dtype), vt_in, input_precision=prec)
    l = l * a + tl.sum(w, 1)
    m = mn

    # Stage 3: Strict ancestors of s (block-tiled `tl.dot` when MAX_ANC >= 8, scalar otherwise!)
    anc_base = anc_table + (b * G_MAX + g) * MAX_ANC
    if TILED_ANC:
        for a0 in range(0, d_s, BK_ANC):
            ak = a0 + tl.arange(0, BK_ANC)
            a_ok = ak < d_s
            anc_loc = tl.load(anc_base + ak, mask=a_ok, other=0)
            if HAS_D_MASK:
                kt_a = tl.load(k_tree + b * kt_b + anc_loc[:, None] * kt_n + kv_h * kt_h + d_offs[None, :], mask=a_ok[:, None] & d_ok[None, :], other=0.0)
                vt_a = tl.load(v_tree + b * vt_b + anc_loc[:, None] * vt_n + kv_h * vt_h + d_offs[None, :], mask=a_ok[:, None] & d_ok[None, :], other=0.0)
            else:
                kt_a = tl.load(k_tree + b * kt_b + anc_loc[:, None] * kt_n + kv_h * kt_h + d_offs[None, :], mask=a_ok[:, None], other=0.0)
                vt_a = tl.load(v_tree + b * vt_b + anc_loc[:, None] * vt_n + kv_h * vt_h + d_offs[None, :], mask=a_ok[:, None], other=0.0)
            sc_a = tl.dot(qt, tl.trans(kt_a), input_precision=prec) * scale
            vis_a = live[:, None] & a_ok[None, :] & (ak[None, :] < a_r[:, None])
            sc_a = tl.where(vis_a, sc_a, -float("inf"))
            mn_a = tl.maximum(m, tl.max(sc_a, 1))
            al_a = tl.where(m > -1e29, tl.exp(m - mn_a), 0.0)
            w_a = tl.where(vis_a, tl.exp(sc_a - mn_a[:, None]), 0.0)
            acc = acc * al_a[:, None] + tl.dot(w_a.to(vt_a.dtype), vt_a, input_precision=prec)
            l = l * al_a + tl.sum(w_a, 1)
            m = mn_a
    else:
        qt_f = qt.to(tl.float32)
        for ak in range(0, MAX_ANC):
            a_live = live & (ak < a_r) & (ak < d_s)
            anc_loc = tl.load(anc_base + ak, mask=(ak < d_s), other=0)
            if HAS_D_MASK:
                kt_a = tl.load(k_tree + b * kt_b + anc_loc * kt_n + kv_h * kt_h + d_offs, mask=d_ok, other=0.0).to(tl.float32)
                vt_a = tl.load(v_tree + b * vt_b + anc_loc * vt_n + kv_h * vt_h + d_offs, mask=d_ok, other=0.0).to(tl.float32)
            else:
                kt_a = tl.load(k_tree + b * kt_b + anc_loc * kt_n + kv_h * kt_h + d_offs).to(tl.float32)
                vt_a = tl.load(v_tree + b * vt_b + anc_loc * vt_n + kv_h * vt_h + d_offs).to(tl.float32)
            sc_a = tl.sum(qt_f * kt_a[None, :], axis=1) * scale
            sc_a = tl.where(a_live, sc_a, -float("inf"))
            mn_a = tl.maximum(m, sc_a)
            al_a = tl.where(m > -1e29, tl.exp(m - mn_a), 0.0)
            w_a = tl.where(a_live, tl.exp(sc_a - mn_a), 0.0)
            acc = acc * al_a[:, None] + w_a[:, None] * vt_a[None, :]
            l = l * al_a + w_a
            m = mn_a

    inv_l = 1.0 / tl.where(live & (l > 0), l, 1.0)
    if not FUSED_PREF:
        l1 = tl.load(lse1 + b * lse_b + qloc * lse_n + h, mask=live, other=-1e30)
        l2 = tl.where(live & (l > 0), m + tl.log(tl.where(l > 0, l, 1.0)), -1e30)
        mx = tl.maximum(l1, l2)
        a1 = tl.where(l1 > -1e29, tl.exp(l1 - mx), 0.0)
        a2 = tl.where(l2 > -1e29, tl.exp(l2 - mx), 0.0)
        if HAS_D_MASK:
            x1 = tl.load(o1 + b * o1_b + qloc[:, None] * o1_n + h[:, None] * o1_h + d_offs[None, :], mask=live[:, None] & d_ok[None, :], other=0.0).to(tl.float32)
        else:
            x1 = tl.load(o1 + b * o1_b + qloc[:, None] * o1_n + h[:, None] * o1_h + d_offs[None, :], mask=live[:, None], other=0.0).to(tl.float32)
        res = (x1 * a1[:, None] + (acc * inv_l[:, None]) * a2[:, None]) / tl.where(live & ((a1 + a2) > 0), a1 + a2, 1.0)[:, None]
    else:
        res = acc * inv_l[:, None]
    if HAS_D_MASK:
        tl.store(out + b * o_b + qloc[:, None] * o_n + h[:, None] * o_h + d_offs[None, :], res.to(out.dtype.element_ty), mask=live[:, None] & d_ok[None, :])
    else:
        tl.store(out + b * o_b + qloc[:, None] * o_n + h[:, None] * o_h + d_offs[None, :], res.to(out.dtype.element_ty), mask=live[:, None])


def dfs_compact_v3(
    q: torch.Tensor, k_pref: torch.Tensor, v_pref: torch.Tensor,
    k_tree: torch.Tensor, v_tree: torch.Tensor,
    depths_2d: torch.Tensor, anc_table: torch.Tensor,
    out: torch.Tensor, scale: float,
    *,
    fused_prefix: bool = True,
    o1: torch.Tensor | None = None,
    lse1: torch.Tensor | None = None,
    bq: int = 16, gh: int | None = None, bk_pref: int = 64,
    pref_lens: torch.Tensor | None = None,
    allow_gqa_pack: bool = True,
    tiled_anc: bool | None = None,
) -> torch.Tensor:
    B, N, HQ, D = q.shape
    HKV = k_tree.shape[2]
    P = k_pref.shape[2]
    G = anc_table.shape[1]
    max_anc = anc_table.shape[2]
    d_pad = max(16, _next_pow2(D))
    ieee = q.dtype == torch.float32
    gh_eff = gh if gh is not None else choose_gh(HQ, HKV, bq, d_pad, ieee, allow_gqa_pack=allow_gqa_pack)
    bk_pref_eff, nw, ns = _choose_bk_pref(d_pad, ieee, bk_pref)
    if gh_eff * bq >= 64 and d_pad >= 128:
        nw = 8
        ns = 1
    use_tiled = (max_anc >= 8) if tiled_anc is None else bool(tiled_anc)
    bk_anc = 16 if (d_pad >= 128 or ieee) else 32
    if not fused_prefix and (o1 is None or lse1 is None):
        o1 = torch.empty_like(q)
        lse1 = torch.empty((B, N, HQ), dtype=torch.float32, device=q.device)
        prefix_lse_v3(q, k_pref, v_pref, o1, lse1, scale, bq=bq, bk=bk_pref, pref_lens=pref_lens)
    do1 = o1 if (not fused_prefix and o1 is not None) else out
    dl1 = lse1 if (not fused_prefix and lse1 is not None) else depths_2d
    pl_t = pref_lens if pref_lens is not None else torch.full((B,), P, dtype=torch.int32, device=q.device)
    _dfs_compact_v3_kernel[(B, HQ // gh_eff, G)](
        q, k_pref, v_pref, k_tree, v_tree, depths_2d, anc_table, do1, dl1, out, scale, pl_t,
        q.stride(0), q.stride(1), q.stride(2),
        k_pref.stride(0), k_pref.stride(1), k_pref.stride(2),
        v_pref.stride(0), v_pref.stride(1), v_pref.stride(2),
        k_tree.stride(0), k_tree.stride(1), k_tree.stride(2),
        v_tree.stride(0), v_tree.stride(1), v_tree.stride(2),
        do1.stride(0), do1.stride(1), do1.stride(2),
        dl1.stride(0), dl1.stride(1) if not fused_prefix else 0,
        out.stride(0), out.stride(1), out.stride(2),
        N, G_MAX=G, MAX_ANC=max(1, max_anc),
        HQ=HQ, HKV=HKV, D=D, D_PAD=d_pad, HAS_D_MASK=(D != d_pad),
        GH=gh_eff, BQ=bq, BK_PREF=bk_pref_eff, BK_ANC=bk_anc,
        FUSED_PREF=fused_prefix, TILED_ANC=use_tiled, IEEE=ieee,
        num_warps=nw, num_stages=ns,
    )
    return out


# ---------------------------------------------------------------------------
# 3. Optimized Grouped Walk v3 (GQA Head Packing + Unrolled Shallow Fast Path!)
# ---------------------------------------------------------------------------

@triton.jit
def _grouped_walk_v3_kernel(
    q, k_pref, v_pref, k_tree, v_tree, parents_2d, o1, lse1, out, scale, pref_len_ptr,
    q_b, q_n, q_h, kp_b, kp_h, kp_s, vp_b, vp_h, vp_s,
    kt_b, kt_n, kt_h, vt_b, vt_n, vt_h,
    o1_b, o1_n, o1_h, lse_b, lse_n, o_b, o_n, o_h,
    N_MAX, HQ: tl.constexpr, HKV: tl.constexpr,
    D: tl.constexpr, D_PAD: tl.constexpr, HAS_D_MASK: tl.constexpr,
    GH: tl.constexpr, BQ: tl.constexpr, BK_PREF: tl.constexpr,
    MAX_DEPTH: tl.constexpr, FUSED_PREF: tl.constexpr, UNROLL_SHALLOW: tl.constexpr,
    IEEE: tl.constexpr,
):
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
    d_offs = tl.arange(0, D_PAD)
    d_ok = d_offs < D

    if HAS_D_MASK:
        qt = tl.load(q + b * q_b + qloc[:, None] * q_n + h[:, None] * q_h + d_offs[None, :], mask=live[:, None] & d_ok[None, :], other=0.0)
    else:
        qt = tl.load(q + b * q_b + qloc[:, None] * q_n + h[:, None] * q_h + d_offs[None, :], mask=live[:, None], other=0.0)

    m = tl.full((GH * BQ,), -1e30, tl.float32)
    l = tl.zeros((GH * BQ,), tl.float32)
    acc = tl.zeros((GH * BQ, D_PAD), tl.float32)
    prec: tl.constexpr = "ieee" if IEEE else "tf32"

    if FUSED_PREF:
        p_len = tl.load(pref_len_ptr + b)
        for k0 in range(0, p_len, BK_PREF):
            p = k0 + tl.arange(0, BK_PREF)
            ok = p < p_len
            if HAS_D_MASK:
                kp = tl.load(k_pref + b * kp_b + kv_h * kp_h + p[:, None] * kp_s + d_offs[None, :], mask=ok[:, None] & d_ok[None, :], other=0.0)
                vp = tl.load(v_pref + b * vp_b + kv_h * vp_h + p[:, None] * vp_s + d_offs[None, :], mask=ok[:, None] & d_ok[None, :], other=0.0)
            else:
                kp = tl.load(k_pref + b * kp_b + kv_h * kp_h + p[:, None] * kp_s + d_offs[None, :], mask=ok[:, None], other=0.0)
                vp = tl.load(v_pref + b * vp_b + kv_h * vp_h + p[:, None] * vp_s + d_offs[None, :], mask=ok[:, None], other=0.0)
            sc = tl.dot(qt, tl.trans(kp), input_precision=prec) * scale
            vis = live[:, None] & ok[None, :]
            sc = tl.where(vis, sc, -float("inf"))
            mn = tl.maximum(m, tl.max(sc, 1))
            a = tl.where(m > -1e29, tl.exp(m - mn), 0.0)
            w = tl.where(vis, tl.exp(sc - mn[:, None]), 0.0)
            acc = acc * a[:, None] + tl.dot(w.to(vp.dtype), vp, input_precision=prec)
            l = l * a + tl.sum(w, 1)
            m = mn

    # Zero-metadata ancestor walk sharing KV loads across GH heads via [GH, BQ, D_PAD] view!
    qt3 = tl.reshape(qt.to(tl.float32), (GH, BQ, D_PAD))
    acc3 = tl.reshape(acc, (GH, BQ, D_PAD))
    m3 = tl.reshape(m, (GH, BQ))
    l3 = tl.reshape(l, (GH, BQ))

    qi = g * BQ + tl.arange(0, BQ)
    q_ok = qi < N_MAX
    cur = qi.to(tl.int32)
    prev = tl.full((BQ,), -1, tl.int32)
    active = q_ok

    if UNROLL_SHALLOW:
        for _step in tl.static_range(0, MAX_DEPTH + 1):
            if HAS_D_MASK:
                kt = tl.load(k_tree + b * kt_b + cur[:, None] * kt_n + kv_h * kt_h + d_offs[None, :], mask=active[:, None] & d_ok[None, :], other=0.0).to(tl.float32)
                vt = tl.load(v_tree + b * vt_b + cur[:, None] * vt_n + kv_h * vt_h + d_offs[None, :], mask=active[:, None] & d_ok[None, :], other=0.0).to(tl.float32)
            else:
                kt = tl.load(k_tree + b * kt_b + cur[:, None] * kt_n + kv_h * kt_h + d_offs[None, :], mask=active[:, None], other=0.0).to(tl.float32)
                vt = tl.load(v_tree + b * vt_b + cur[:, None] * vt_n + kv_h * vt_h + d_offs[None, :], mask=active[:, None], other=0.0).to(tl.float32)
            sc3 = tl.sum(qt3 * kt[None, :, :], axis=2) * scale
            sc3 = tl.where(active[None, :], sc3, -float("inf"))
            mn3 = tl.maximum(m3, sc3)
            a3 = tl.where(m3 > -1e29, tl.exp(m3 - mn3), 0.0)
            w3 = tl.where(active[None, :], tl.exp(sc3 - mn3), 0.0)
            acc3 = acc3 * a3[:, :, None] + w3[:, :, None] * vt[None, :, :]
            l3 = l3 * a3 + w3
            m3 = mn3
            if _step < MAX_DEPTH:
                prev = cur
                cur = tl.load(parents_2d + b * N_MAX + cur, mask=active, other=0)
                active = q_ok & (cur != prev)
    else:
        step = 0
        while (step <= MAX_DEPTH) & (tl.sum(active.to(tl.int32), 0) > 0):
            if HAS_D_MASK:
                kt = tl.load(k_tree + b * kt_b + cur[:, None] * kt_n + kv_h * kt_h + d_offs[None, :], mask=active[:, None] & d_ok[None, :], other=0.0).to(tl.float32)
                vt = tl.load(v_tree + b * vt_b + cur[:, None] * vt_n + kv_h * vt_h + d_offs[None, :], mask=active[:, None] & d_ok[None, :], other=0.0).to(tl.float32)
            else:
                kt = tl.load(k_tree + b * kt_b + cur[:, None] * kt_n + kv_h * kt_h + d_offs[None, :], mask=active[:, None], other=0.0).to(tl.float32)
                vt = tl.load(v_tree + b * vt_b + cur[:, None] * vt_n + kv_h * vt_h + d_offs[None, :], mask=active[:, None], other=0.0).to(tl.float32)
            sc3 = tl.sum(qt3 * kt[None, :, :], axis=2) * scale
            sc3 = tl.where(active[None, :], sc3, -float("inf"))
            mn3 = tl.maximum(m3, sc3)
            a3 = tl.where(m3 > -1e29, tl.exp(m3 - mn3), 0.0)
            w3 = tl.where(active[None, :], tl.exp(sc3 - mn3), 0.0)
            acc3 = acc3 * a3[:, :, None] + w3[:, :, None] * vt[None, :, :]
            l3 = l3 * a3 + w3
            m3 = mn3
            prev = cur
            cur = tl.load(parents_2d + b * N_MAX + cur, mask=active, other=0)
            active = q_ok & (cur != prev)
            step += 1

    acc = tl.reshape(acc3, (GH * BQ, D_PAD))
    m = tl.reshape(m3, (GH * BQ,))
    l = tl.reshape(l3, (GH * BQ,))

    inv_l = 1.0 / tl.where(live & (l > 0), l, 1.0)
    if not FUSED_PREF:
        l1 = tl.load(lse1 + b * lse_b + qloc * lse_n + h, mask=live, other=-1e30)
        l2 = tl.where(live & (l > 0), m + tl.log(tl.where(l > 0, l, 1.0)), -1e30)
        mx = tl.maximum(l1, l2)
        a1 = tl.where(l1 > -1e29, tl.exp(l1 - mx), 0.0)
        a2 = tl.where(l2 > -1e29, tl.exp(l2 - mx), 0.0)
        if HAS_D_MASK:
            x1 = tl.load(o1 + b * o1_b + qloc[:, None] * o1_n + h[:, None] * o1_h + d_offs[None, :], mask=live[:, None] & d_ok[None, :], other=0.0).to(tl.float32)
        else:
            x1 = tl.load(o1 + b * o1_b + qloc[:, None] * o1_n + h[:, None] * o1_h + d_offs[None, :], mask=live[:, None], other=0.0).to(tl.float32)
        res = (x1 * a1[:, None] + (acc * inv_l[:, None]) * a2[:, None]) / tl.where(live & ((a1 + a2) > 0), a1 + a2, 1.0)[:, None]
    else:
        res = acc * inv_l[:, None]
    if HAS_D_MASK:
        tl.store(out + b * o_b + qloc[:, None] * o_n + h[:, None] * o_h + d_offs[None, :], res.to(out.dtype.element_ty), mask=live[:, None] & d_ok[None, :])
    else:
        tl.store(out + b * o_b + qloc[:, None] * o_n + h[:, None] * o_h + d_offs[None, :], res.to(out.dtype.element_ty), mask=live[:, None])


def grouped_walk_v3(
    q: torch.Tensor, k_pref: torch.Tensor, v_pref: torch.Tensor,
    k_tree: torch.Tensor, v_tree: torch.Tensor,
    parents_2d: torch.Tensor, out: torch.Tensor, scale: float,
    *,
    fused_prefix: bool = True,
    o1: torch.Tensor | None = None,
    lse1: torch.Tensor | None = None,
    bq: int = 16, gh: int | None = None, bk_pref: int = 64,
    max_depth: int = 3, pref_lens: torch.Tensor | None = None,
    allow_gqa_pack: bool = True,
    unroll_shallow: bool | None = None,
) -> torch.Tensor:
    B, N, HQ, D = q.shape
    HKV = k_tree.shape[2]
    P = k_pref.shape[2]
    d_pad = max(16, _next_pow2(D))
    ieee = q.dtype == torch.float32
    gh_eff = gh if gh is not None else choose_gh(HQ, HKV, bq, d_pad, ieee, allow_gqa_pack=allow_gqa_pack)
    bk_pref_eff, nw, ns = _choose_bk_pref(d_pad, ieee, bk_pref)
    if gh_eff * bq >= 64 and d_pad >= 128:
        nw = 8
        ns = 1
    unroll = False if unroll_shallow is None else bool(unroll_shallow)
    if not fused_prefix and (o1 is None or lse1 is None):
        o1 = torch.empty_like(q)
        lse1 = torch.empty((B, N, HQ), dtype=torch.float32, device=q.device)
        prefix_lse_v3(q, k_pref, v_pref, o1, lse1, scale, bq=bq, bk=bk_pref, pref_lens=pref_lens)
    do1 = o1 if (not fused_prefix and o1 is not None) else out
    dl1 = lse1 if (not fused_prefix and lse1 is not None) else parents_2d
    pl_t = pref_lens if pref_lens is not None else torch.full((B,), P, dtype=torch.int32, device=q.device)
    _grouped_walk_v3_kernel[(B, HQ // gh_eff, math.ceil(N / bq))](
        q, k_pref, v_pref, k_tree, v_tree, parents_2d, do1, dl1, out, scale, pl_t,
        q.stride(0), q.stride(1), q.stride(2),
        k_pref.stride(0), k_pref.stride(1), k_pref.stride(2),
        v_pref.stride(0), v_pref.stride(1), v_pref.stride(2),
        k_tree.stride(0), k_tree.stride(1), k_tree.stride(2),
        v_tree.stride(0), v_tree.stride(1), v_tree.stride(2),
        do1.stride(0), do1.stride(1), do1.stride(2),
        dl1.stride(0), dl1.stride(1) if not fused_prefix else 0,
        out.stride(0), out.stride(1), out.stride(2),
        N, HQ=HQ, HKV=HKV, D=D, D_PAD=d_pad, HAS_D_MASK=(D != d_pad),
        GH=gh_eff, BQ=bq, BK_PREF=bk_pref_eff, MAX_DEPTH=max(0, max_depth),
        FUSED_PREF=fused_prefix, UNROLL_SHALLOW=unroll, IEEE=ieee,
        num_warps=nw, num_stages=ns,
    )
    return out
