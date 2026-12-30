"""DFS-derived compact tree attention kernels (GOAL.md Section 8).

Zero visibility bitmaps. Zero per-group union lists. Zero CPU prep / H2D.
Consumes DFS-ordered `parents` and `depths` (optionally with a tiny GPU-built
ancestor index table shared across all Transformer layers).

Provides:
  1. `build_dfs_metadata_gpu`: GPU Triton kernel computing `depths` (optional)
     and compact `[B * num_groups, MAX_ANC]` strict-ancestor table for multi-layer reuse.
  2. `dfs_compact_tree_part`: drop-in replacement for Spancast `_tree_part`
     (paged KV, GQA packing, fused (o1, lse1) merge, arbitrary D in {32,64,128,256,512}).
     Also supports `has_prefix=False` returning (out, natural_lse) for standalone benchmarks.
  3. `dfs_compact_single_tile`: fused prefix+tree attention in ONE kernel
     (no separate prefix call, no intermediate o1/lse1 traffic, no merge).
     Specialized for SIDECAR (P=80, depth<=4), OpenOneRec-1.7B, and short-prefix workloads.
  4. `dfs_compact_tree_window`: sliding-window DFS-compact kernel (Gemma 4 E2B D=256),
     eliminating Spancast's unrolled NW*32 bitmask popcount and dense tree traversal.
"""
from __future__ import annotations

import math

import torch
import triton
import triton.language as tl


@triton.jit
def _build_anc_table_kernel(
    parents,      # [T] int32 local DFS parents (p[0] == 0, 0 <= p[i] < i)
    depths,       # [T] int32 depths
    cu,           # [B + 1] int32 sequence offsets
    anc_table,    # [B, MAX_GROUPS, MAX_ANC] int32 local strict ancestor indices
    MAX_GROUPS: tl.constexpr,
    MAX_ANC: tl.constexpr,
    BQ: tl.constexpr,
):
    r = tl.program_id(0)
    g_id = tl.program_id(1)
    c0 = tl.load(cu + r)
    n = tl.load(cu + r + 1) - c0
    s = g_id * BQ
    if s >= n:
        return
    d_s = tl.load(depths + c0 + s)
    # Walk from parent(s) up to root; write in root-to-parent order [0 .. d_s-1].
    cur = tl.load(parents + c0 + s)
    step = 0
    while step < d_s:
        idx = d_s - 1 - step
        if idx < MAX_ANC:
            tl.store(anc_table + (r * MAX_GROUPS + g_id) * MAX_ANC + idx, cur)
        cur = tl.load(parents + c0 + cur)
        step += 1


def compute_dfs_depths_and_anc_gpu(
    parents: torch.Tensor,
    depths: torch.Tensor,
    cu: torch.Tensor,
    max_groups: int,
    max_anc: int,
    bq: int = 16,
) -> torch.Tensor:
    """Build compact GPU-resident `[B, max_groups, max_anc]` strict-ancestor table."""
    b = cu.shape[0] - 1
    anc_table = torch.empty((b, max_groups, max_anc), device=parents.device, dtype=torch.int32)
    if max_anc > 0:
        _build_anc_table_kernel[(b, max_groups)](
            parents, depths, cu, anc_table, MAX_GROUPS=max_groups, MAX_ANC=max_anc, BQ=bq, num_warps=1
        )
    return anc_table


@triton.jit
def _compute_dfs_group_meta(depths_ptr, c0, s, n, BQ: tl.constexpr):
    """Load group depths and derive on-chip (a_i, next_le) purely from DFS preorder."""
    q_idx = tl.arange(0, BQ)
    g_pos = s + q_idx
    g_ok = g_pos < n
    d_grp = tl.load(depths_ptr + c0 + g_pos, mask=g_ok, other=0)

    # Pairwise 2D [BQ, BQ]: row=i (query), col=j (key/intermediate)
    ii = q_idx[:, None]
    jj = q_idx[None, :]
    # a_i = min_{0 <= j <= i} d_grp[j]
    d_for_a = tl.where((jj <= ii) & g_ok[None, :], d_grp[None, :], 2147483647)
    a_i = tl.min(d_for_a, axis=1)

    # next_le[k] = min { j > k : d_grp[j] <= d_grp[k] } (or BQ if none)
    # Using row=k, col=j:
    le_mask = (jj > ii) & (d_grp[None, :] <= d_grp[:, None]) & g_ok[None, :]
    next_le = tl.min(tl.where(le_mask, jj, BQ), axis=1)
    return d_grp, a_i, next_le


@triton.jit
def _dfs_compact_tree_part_kernel(
    q, kv, bt, depths, anc_table, cu, start, o1, lse1, out, lse_out, scale,
    bt_stride, kv_b, kv_h, kv_n, q_t, q_h, o_t, o_h, lse_h, lo_t,
    MAX_GROUPS: tl.constexpr,
    MAX_ANC: tl.constexpr,
    GQ: tl.constexpr,
    GS: tl.constexpr,
    NS: tl.constexpr,
    D: tl.constexpr,
    BS: tl.constexpr,
    BQ: tl.constexpr,
    BK_ANC: tl.constexpr,
    HAS_PREFIX: tl.constexpr,
    WRITE_LSE: tl.constexpr,
    USE_ANC_TABLE: tl.constexpr,
    parents_ptr,
    HAS_PARTIAL_D: tl.constexpr,
    D_TILE: tl.constexpr,
    SINGLE_PASS_32: tl.constexpr = False,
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
    qi_local = row // GS          # 0 .. BQ-1
    jh = sub * GS + (row % GS)
    h = g * GQ + jh
    i = s + qi_local
    live = (i < n) & (jh < GQ)
    t = c0 + i

    d_grp, a_grp, next_le = _compute_dfs_group_meta(depths, c0, s, n, BQ)
    # Broadcast a_i to R rows via gather-style masked reduction (avoids dynamic indexing).
    qi_eq = qi_local[:, None] == tl.arange(0, BQ)[None, :]
    a_row = tl.sum(tl.where(qi_eq, a_grp[None, :], 0), axis=1)
    d_s = tl.load(depths + c0 + s)

    d_offs = tl.arange(0, D_TILE)
    qt = tl.load(q + t[:, None] * q_t + h[:, None] * q_h + d_offs[None, :], mask=live[:, None], other=0.0)
    if HAS_PARTIAL_D:
        qt1 = tl.load(q + t[:, None] * q_t + h[:, None] * q_h + D_TILE + d_offs[None, :], mask=live[:, None], other=0.0)

    m = tl.full((R,), -1e30, tl.float32)
    l = tl.zeros((R,), tl.float32)
    acc = tl.zeros((R, D_TILE), tl.float32)
    if HAS_PARTIAL_D:
        acc1 = tl.zeros((R, D_TILE), tl.float32)

    if SINGLE_PASS_32:
        # Single-pass BK=32 tile: packs [StrictAncestors(s), {s .. s+BQ-1}] into one
        # tl.dot(Q, K^T) and one tl.dot(P, V) with zero online-softmax rescaling.
        col = tl.arange(0, 32)
        is_anc = col < d_s
        in_idx = col - d_s
        is_in = (col >= d_s) & (in_idx < BQ) & ((s + in_idx) < n)
        anc_base = anc_table + (r * MAX_GROUPS + b_idx) * MAX_ANC
        anc_local = tl.load(anc_base + tl.where(is_anc, col, 0), mask=is_anc, other=0)
        k_local = tl.where(is_anc, anc_local, s + tl.maximum(in_idx, 0))
        k_ok = is_anc | is_in
        k_p = s0 + k_local
        k_off = (
            tl.load(bt + r * bt_stride + k_p // BS, mask=k_ok, other=0).to(tl.int64) * kv_b
            + g * kv_h
            + (k_p % BS) * kv_n
        )
        kt = tl.load(kv + k_off[:, None] + d_offs[None, :], mask=k_ok[:, None], other=0.0)
        sc = tl.dot(qt, tl.trans(kt))
        if HAS_PARTIAL_D:
            kt1 = tl.load(kv + k_off[:, None] + D_TILE + d_offs[None, :], mask=k_ok[:, None], other=0.0)
            sc = sc + tl.dot(qt1, tl.trans(kt1))
        sc = sc * scale
        in_clamped = tl.maximum(tl.minimum(in_idx, BQ - 1), 0)
        nl_col = tl.sum(tl.where(in_clamped[:, None] == tl.arange(0, BQ)[None, :], next_le[None, :], 0), axis=1)
        vis_anc = is_anc[None, :] & (col[None, :] < a_row[:, None])
        vis_in = is_in[None, :] & (in_idx[None, :] <= qi_local[:, None]) & (qi_local[:, None] < nl_col[None, :])
        vis = live[:, None] & (vis_anc | vis_in)
        sc = tl.where(vis, sc, -float("inf"))
        m = tl.max(sc, axis=1)
        w = tl.where(vis, tl.exp(sc - m[:, None]), 0.0)
        l = tl.sum(w, axis=1)
        vt = tl.load(kv + k_off[:, None] + D + d_offs[None, :], mask=k_ok[:, None], other=0.0)
        acc = tl.dot(w.to(vt.dtype), vt)
        if HAS_PARTIAL_D:
            vt1 = tl.load(kv + k_off[:, None] + D + D_TILE + d_offs[None, :], mask=k_ok[:, None], other=0.0)
            acc1 = tl.dot(w.to(vt1.dtype), vt1)
    else:
        # ---- Step 1: In-group consecutive keys {s, ..., s + BQ - 1} (coalesced!) ----
        kj = tl.arange(0, BQ)
        k_local = s + kj
        k_ok = k_local < n
        k_p = s0 + k_local
        k_off = (
            tl.load(bt + r * bt_stride + k_p // BS, mask=k_ok, other=0).to(tl.int64) * kv_b
            + g * kv_h
            + (k_p % BS) * kv_n
        )
        kt = tl.load(kv + k_off[:, None] + d_offs[None, :], mask=k_ok[:, None], other=0.0)
        sc = tl.dot(qt, tl.trans(kt))
        if HAS_PARTIAL_D:
            kt1 = tl.load(kv + k_off[:, None] + D_TILE + d_offs[None, :], mask=k_ok[:, None], other=0.0)
            sc = sc + tl.dot(qt1, tl.trans(kt1))
        sc = sc * scale

        # Exact DFS in-group visibility: k <= i_q < next_le[k]
        vis_in = live[:, None] & k_ok[None, :] & (kj[None, :] <= qi_local[:, None]) & (qi_local[:, None] < next_le[None, :])
        sc = tl.where(vis_in, sc, -float("inf"))
        mn = tl.maximum(m, tl.max(sc, 1))
        w = tl.where(vis_in, tl.exp(sc - mn[:, None]), 0.0)
        vt = tl.load(kv + k_off[:, None] + D + d_offs[None, :], mask=k_ok[:, None], other=0.0)
        acc = tl.dot(w.to(vt.dtype), vt)
        if HAS_PARTIAL_D:
            vt1 = tl.load(kv + k_off[:, None] + D + D_TILE + d_offs[None, :], mask=k_ok[:, None], other=0.0)
            acc1 = tl.dot(w.to(vt1.dtype), vt1)
        l = tl.sum(w, 1)
        m = mn

        # ---- Step 2: Strict ancestor keys StrictAncestors(s) (length d_s) ----
        if USE_ANC_TABLE:
            anc_base = anc_table + (r * MAX_GROUPS + b_idx) * MAX_ANC
            for a0 in range(0, d_s, BK_ANC):
                ak = a0 + tl.arange(0, BK_ANC)
                a_ok = ak < d_s
                anc_local = tl.load(anc_base + ak, mask=a_ok, other=0)
                a_p = s0 + anc_local
                a_off = (
                    tl.load(bt + r * bt_stride + a_p // BS, mask=a_ok, other=0).to(tl.int64) * kv_b
                    + g * kv_h
                    + (a_p % BS) * kv_n
                )
                kt = tl.load(kv + a_off[:, None] + d_offs[None, :], mask=a_ok[:, None], other=0.0)
                sc = tl.dot(qt, tl.trans(kt))
                if HAS_PARTIAL_D:
                    kt1 = tl.load(kv + a_off[:, None] + D_TILE + d_offs[None, :], mask=a_ok[:, None], other=0.0)
                    sc = sc + tl.dot(qt1, tl.trans(kt1))
                sc = sc * scale
                vis_a = live[:, None] & a_ok[None, :] & (ak[None, :] < a_row[:, None])
                sc = tl.where(vis_a, sc, -float("inf"))
                mn = tl.maximum(m, tl.max(sc, 1))
                alpha = tl.exp(m - mn)
                w = tl.where(vis_a, tl.exp(sc - mn[:, None]), 0.0)
                vt = tl.load(kv + a_off[:, None] + D + d_offs[None, :], mask=a_ok[:, None], other=0.0)
                acc = acc * alpha[:, None] + tl.dot(w.to(vt.dtype), vt)
                if HAS_PARTIAL_D:
                    vt1 = tl.load(kv + a_off[:, None] + D + D_TILE + d_offs[None, :], mask=a_ok[:, None], other=0.0)
                    acc1 = acc1 * alpha[:, None] + tl.dot(w.to(vt1.dtype), vt1)
                l = l * alpha + tl.sum(w, 1)
                m = mn
        else:
            # On-chip strict-ancestor walk: zero metadata buffer, zero pre-kernel launch!
            cur = tl.load(parents_ptr + c0 + s)
            d_cur = d_s - 1
            while d_cur >= 0:
                ap_w = s0 + cur
                aoff_w = tl.load(bt + r * bt_stride + ap_w // BS).to(tl.int64) * kv_b + g * kv_h + (ap_w % BS) * kv_n
                kv_k = tl.load(kv + aoff_w + d_offs).to(tl.float32)
                sc_w = tl.sum(qt.to(tl.float32) * kv_k[None, :], axis=1)
                if HAS_PARTIAL_D:
                    kv_k1 = tl.load(kv + aoff_w + D_TILE + d_offs).to(tl.float32)
                    sc_w = sc_w + tl.sum(qt1.to(tl.float32) * kv_k1[None, :], axis=1)
                sc_w = sc_w * scale
                vis_aw = live & (d_cur < a_row)
                sc_w = tl.where(vis_aw, sc_w, -float("inf"))
                mn_w = tl.maximum(m, sc_w)
                alpha_w = tl.exp(m - mn_w)
                w_w = tl.where(vis_aw, tl.exp(sc_w - mn_w), 0.0)
                kv_v = tl.load(kv + aoff_w + D + d_offs).to(tl.float32)
                acc = acc * alpha_w[:, None] + w_w[:, None] * kv_v[None, :]
                if HAS_PARTIAL_D:
                    kv_v1 = tl.load(kv + aoff_w + D + D_TILE + d_offs).to(tl.float32)
                    acc1 = acc1 * alpha_w[:, None] + w_w[:, None] * kv_v1[None, :]
                l = l * alpha_w + w_w
                m = mn_w
                cur = tl.load(parents_ptr + c0 + cur)
                d_cur -= 1

    inv_l = 1.0 / tl.where(live, l, 1.0)
    if HAS_PREFIX:
        l1 = tl.load(lse1 + h * lse_h + t, mask=live, other=0.0)
        l2 = m + tl.log(tl.where(live, l, 1.0))
        mx = tl.maximum(l1, l2)
        a1 = tl.exp(l1 - mx)
        a2 = tl.exp(l2 - mx)
        inv_sum = 1.0 / (a1 + a2)
        x1 = tl.load(o1 + t[:, None] * o_t + h[:, None] * o_h + d_offs[None, :], mask=live[:, None], other=0.0).to(tl.float32)
        res = (x1 * a1[:, None] + (acc * inv_l[:, None]) * a2[:, None]) * inv_sum[:, None]
        tl.store(out + t[:, None] * o_t + h[:, None] * o_h + d_offs[None, :], res.to(out.dtype.element_ty), mask=live[:, None])
        if HAS_PARTIAL_D:
            x1_1 = tl.load(o1 + t[:, None] * o_t + h[:, None] * o_h + D_TILE + d_offs[None, :], mask=live[:, None], other=0.0).to(tl.float32)
            res1 = (x1_1 * a1[:, None] + (acc1 * inv_l[:, None]) * a2[:, None]) * inv_sum[:, None]
            tl.store(out + t[:, None] * o_t + h[:, None] * o_h + D_TILE + d_offs[None, :], res1.to(out.dtype.element_ty), mask=live[:, None])
        if WRITE_LSE:
            tl.store(lse_out + h * lo_t + t, mx + tl.log(a1 + a2), mask=live)
    else:
        res = acc * inv_l[:, None]
        tl.store(out + t[:, None] * o_t + h[:, None] * o_h + d_offs[None, :], res.to(out.dtype.element_ty), mask=live[:, None])
        if HAS_PARTIAL_D:
            res1 = acc1 * inv_l[:, None]
            tl.store(out + t[:, None] * o_t + h[:, None] * o_h + D_TILE + d_offs[None, :], res1.to(out.dtype.element_ty), mask=live[:, None])
        if WRITE_LSE:
            tl.store(lse_out + h * lo_t + t, m + tl.log(tl.where(live, l, 1.0)), mask=live)


def dfs_compact_tree_part(
    q: torch.Tensor,
    kv_cache: torch.Tensor,
    block_table: torch.Tensor,
    depths: torch.Tensor,
    cu: torch.Tensor,
    start: torch.Tensor,
    out: torch.Tensor,
    scale: float,
    most: int,
    *,
    o1: torch.Tensor | None = None,
    lse1: torch.Tensor | None = None,
    lse_out: torch.Tensor | None = None,
    anc_table: torch.Tensor | None = None,
    parents: torch.Tensor | None = None,
    bq: int = 16,
    bk_anc: int = 16,
    max_gs: int | None = None,
    single_pass_32: bool | None = None,
    num_warps: int = 4,
) -> torch.Tensor:
    """Launch DFS-compact tree attention (with or without fused prefix merge)."""
    T, H, D = q.shape
    _, KVH, BS, _ = kv_cache.shape
    assert D in (32, 64, 128, 256, 512), f"unsupported D={D}"
    has_partial_d = D == 512
    d_tile = 256 if has_partial_d else D
    GQ = H // KVH
    B = cu.shape[0] - 1
    num_groups = math.ceil(most / bq)
    if max_gs is None:
        # Occupancy-aware head-group size: unpack GQA when grid < 48 SMs (Ada).
        gs_cap = 2 if (B * KVH * num_groups < 48 and GQ >= 2) else 4
    else:
        gs_cap = max_gs
    GS = min(triton.next_power_of_2(GQ), gs_cap)
    # Ensure R = BQ * GS >= 16 for tl.dot.
    assert bq >= 16 and bq * GS >= 16
    NS = math.ceil(GQ / GS)
    use_anc = anc_table is not None
    if not use_anc:
        assert parents is not None, "must provide either anc_table or parents"
    max_anc = anc_table.shape[2] if use_anc else 0
    max_groups = anc_table.shape[1] if use_anc else num_groups
    if single_pass_32 is None:
        use_sp32 = bool(use_anc and bq == 16 and (max_anc + bq <= 32))
    else:
        use_sp32 = bool(single_pass_32)
        if use_sp32:
            assert use_anc and bq == 16 and (max_anc + bq <= 32)
    has_prefix = o1 is not None and lse1 is not None
    write_lse = lse_out is not None
    dummy_anc = anc_table if use_anc else depths
    dummy_p = parents if not use_anc else depths
    dummy_o1 = o1 if has_prefix else out
    dummy_lse1 = lse1 if has_prefix else depths
    dummy_lse_out = lse_out if write_lse else depths
    lse_h = lse1.stride(0) if has_prefix else 0
    lo_t = lse_out.stride(0) if write_lse else 0

    _dfs_compact_tree_part_kernel[(B, KVH * NS, num_groups)](
        q, kv_cache, block_table, depths, dummy_anc, cu, start,
        dummy_o1, dummy_lse1, out, dummy_lse_out, scale,
        block_table.stride(0), kv_cache.stride(0), kv_cache.stride(1), kv_cache.stride(2),
        q.stride(0), q.stride(1), out.stride(0), out.stride(1), lse_h, lo_t,
        MAX_GROUPS=max_groups, MAX_ANC=max(max_anc, 1),
        GQ=GQ, GS=GS, NS=NS, D=D, BS=BS, BQ=bq, BK_ANC=bk_anc,
        HAS_PREFIX=has_prefix, WRITE_LSE=write_lse, USE_ANC_TABLE=use_anc,
        parents_ptr=dummy_p, HAS_PARTIAL_D=has_partial_d, D_TILE=d_tile,
        SINGLE_PASS_32=use_sp32,
        num_warps=num_warps,
    )
    return out


# ---------------------------------------------------------------------------
# Single-Tile Fused Prefix + Tree DFS-Compact Kernel (SIDECAR / OpenOneRec)
# ---------------------------------------------------------------------------

@triton.jit
def _dfs_compact_single_tile_kernel(
    q, kv, bt, depths, parents_ptr, anc_table, cu, start, out, scale,
    bt_stride, kv_b, kv_h, kv_n, q_t, q_h, o_t, o_h,
    MAX_GROUPS: tl.constexpr,
    MAX_ANC: tl.constexpr,
    GQ: tl.constexpr,
    GS: tl.constexpr,
    NS: tl.constexpr,
    D: tl.constexpr,
    BS: tl.constexpr,
    BQ: tl.constexpr,
    BK_PREF: tl.constexpr,
    SINGLE_TILE_PREF_TREE: tl.constexpr,
    USE_ANC_TABLE: tl.constexpr,
):
    """Fused prefix + DFS-compact tree attention in ONE kernel.

    Eliminates the separate FlashInfer prefix call, intermediate o1/lse1 HBM
    round-trip, and external softmax-state merge!
    """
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
    qi_local = row // GS
    jh = sub * GS + (row % GS)
    h = g * GQ + jh
    i = s + qi_local
    live = (i < n) & (jh < GQ)
    t = c0 + i

    d_grp, a_grp, next_le = _compute_dfs_group_meta(depths, c0, s, n, BQ)
    qi_eq = qi_local[:, None] == tl.arange(0, BQ)[None, :]
    a_row = tl.sum(tl.where(qi_eq, a_grp[None, :], 0), axis=1)
    d_s = tl.load(depths + c0 + s)

    d_offs = tl.arange(0, D)
    qt = tl.load(q + t[:, None] * q_t + h[:, None] * q_h + d_offs[None, :], mask=live[:, None], other=0.0)

    if SINGLE_TILE_PREF_TREE:
        # Entire visible union (prefix s0 + strict ancestors d_s + BQ group keys) <= BK_PREF (e.g. 128)!
        # Pack ALL keys into ONE tensor-core QK and PV tile!
        col = tl.arange(0, BK_PREF)
        is_pref = col < s0
        anc_idx = col - s0
        is_anc = (col >= s0) & (anc_idx < d_s)
        in_idx = col - (s0 + d_s)
        is_in = (col >= s0 + d_s) & (in_idx < BQ) & ((s + in_idx) < n)

        # Build key positions p in paged KV cache:
        p = tl.where(is_pref, col, 0)
        if USE_ANC_TABLE:
            anc_base = anc_table + (r * MAX_GROUPS + b_idx) * MAX_ANC
            anc_local = tl.load(anc_base + tl.where(is_anc, anc_idx, 0), mask=is_anc, other=0)
            p = tl.where(is_anc, s0 + anc_local, p)
        else:
            # For shallow tries (depth <= 4), compute via tiny scalar walk into registers is awkward;
            # single_tile uses anc_table (or specialized depth<=4 path below).
            pass
        p = tl.where(is_in, s0 + s + in_idx, p)
        k_ok = is_pref | is_anc | is_in

        k_off = (
            tl.load(bt + r * bt_stride + p // BS, mask=k_ok, other=0).to(tl.int64) * kv_b
            + g * kv_h
            + (p % BS) * kv_n
        )
        kt = tl.load(kv + k_off[:, None] + d_offs[None, :], mask=k_ok[:, None], other=0.0)
        sc = tl.dot(qt, tl.trans(kt)) * scale

        # Compute exact visibility mask across all 3 regions:
        #  1. prefix: always visible to live rows
        #  2. strict ancestors: anc_idx < a_row
        #  3. in-group: in_idx <= qi_local < next_le[in_idx]
        in_clamped = tl.maximum(tl.minimum(in_idx, BQ - 1), 0)
        # Gather next_le[in_clamped]
        nl_eq = in_clamped[:, None] == tl.arange(0, BQ)[None, :]
        nl_col = tl.sum(tl.where(nl_eq, next_le[None, :], 0), axis=1)

        vis_pref = is_pref[None, :]
        vis_anc = is_anc[None, :] & (anc_idx[None, :] < a_row[:, None])
        vis_in = is_in[None, :] & (in_idx[None, :] <= qi_local[:, None]) & (qi_local[:, None] < nl_col[None, :])
        vis = live[:, None] & (vis_pref | vis_anc | vis_in)

        sc = tl.where(vis, sc, -float("inf"))
        mn = tl.max(sc, axis=1)
        w = tl.where(vis, tl.exp(sc - mn[:, None]), 0.0)
        l = tl.sum(w, axis=1)
        vt = tl.load(kv + k_off[:, None] + D + d_offs[None, :], mask=k_ok[:, None], other=0.0)
        acc = tl.dot(w.to(vt.dtype), vt)
        res = acc / tl.where(live, l, 1.0)[:, None]
        tl.store(out + t[:, None] * o_t + h[:, None] * o_h + d_offs[None, :], res.to(out.dtype.element_ty), mask=live[:, None])
    else:
        # Multi-tile fused prefix + compact tree (still zero prefix split, zero o1/lse1 HBM traffic!).
        m = tl.full((R,), -1e30, tl.float32)
        l = tl.zeros((R,), tl.float32)
        acc = tl.zeros((R, D), tl.float32)

        # Prefix loop
        for k0 in range(0, s0, BK_PREF):
            p = k0 + tl.arange(0, BK_PREF)
            ok = p < s0
            off = (
                tl.load(bt + r * bt_stride + p // BS, mask=ok, other=0).to(tl.int64) * kv_b
                + g * kv_h
                + (p % BS) * kv_n
            )
            kt = tl.load(kv + off[:, None] + d_offs[None, :], mask=ok[:, None], other=0.0)
            sc = tl.dot(qt, tl.trans(kt)) * scale
            vis = live[:, None] & ok[None, :]
            sc = tl.where(vis, sc, -float("inf"))
            mn = tl.maximum(m, tl.max(sc, 1))
            alpha = tl.exp(m - mn)
            w = tl.where(vis, tl.exp(sc - mn[:, None]), 0.0)
            vt = tl.load(kv + off[:, None] + D + d_offs[None, :], mask=ok[:, None], other=0.0)
            acc = acc * alpha[:, None] + tl.dot(w.to(vt.dtype), vt)
            l = l * alpha + tl.sum(w, 1)
            m = mn

        # Strict ancestors (via anc_table or on-chip walk)
        if USE_ANC_TABLE:
            anc_base = anc_table + (r * MAX_GROUPS + b_idx) * MAX_ANC
            for a0 in range(0, d_s, 16):
                ak = a0 + tl.arange(0, 16)
                a_ok = ak < d_s
                anc_local = tl.load(anc_base + ak, mask=a_ok, other=0)
                a_p = s0 + anc_local
                a_off = (
                    tl.load(bt + r * bt_stride + a_p // BS, mask=a_ok, other=0).to(tl.int64) * kv_b
                    + g * kv_h
                    + (a_p % BS) * kv_n
                )
                kt = tl.load(kv + a_off[:, None] + d_offs[None, :], mask=a_ok[:, None], other=0.0)
                sc = tl.dot(qt, tl.trans(kt)) * scale
                vis_a = live[:, None] & a_ok[None, :] & (ak[None, :] < a_row[:, None])
                sc = tl.where(vis_a, sc, -float("inf"))
                mn = tl.maximum(m, tl.max(sc, 1))
                alpha = tl.exp(m - mn)
                w = tl.where(vis_a, tl.exp(sc - mn[:, None]), 0.0)
                vt = tl.load(kv + a_off[:, None] + D + d_offs[None, :], mask=a_ok[:, None], other=0.0)
                acc = acc * alpha[:, None] + tl.dot(w.to(vt.dtype), vt)
                l = l * alpha + tl.sum(w, 1)
                m = mn
        else:
            cur = tl.load(parents_ptr + c0 + s)
            d_cur = d_s - 1
            while d_cur >= 0:
                ap_w = s0 + cur
                aoff_w = tl.load(bt + r * bt_stride + ap_w // BS).to(tl.int64) * kv_b + g * kv_h + (ap_w % BS) * kv_n
                kv_k = tl.load(kv + aoff_w + d_offs).to(tl.float32)
                sc_w = tl.sum(qt.to(tl.float32) * kv_k[None, :], axis=1) * scale
                vis_aw = live & (d_cur < a_row)
                sc_w = tl.where(vis_aw, sc_w, -float("inf"))
                mn_w = tl.maximum(m, sc_w)
                alpha_w = tl.exp(m - mn_w)
                w_w = tl.where(vis_aw, tl.exp(sc_w - mn_w), 0.0)
                kv_v = tl.load(kv + aoff_w + D + d_offs).to(tl.float32)
                acc = acc * alpha_w[:, None] + w_w[:, None] * kv_v[None, :]
                l = l * alpha_w + w_w
                m = mn_w
                cur = tl.load(parents_ptr + c0 + cur)
                d_cur -= 1

        # In-group consecutive keys {s .. s + BQ - 1}
        kj = tl.arange(0, BQ)
        k_local = s + kj
        k_ok = k_local < n
        k_p = s0 + k_local
        k_off = (
            tl.load(bt + r * bt_stride + k_p // BS, mask=k_ok, other=0).to(tl.int64) * kv_b
            + g * kv_h
            + (k_p % BS) * kv_n
        )
        kt = tl.load(kv + k_off[:, None] + d_offs[None, :], mask=k_ok[:, None], other=0.0)
        sc = tl.dot(qt, tl.trans(kt)) * scale
        vis_in = live[:, None] & k_ok[None, :] & (kj[None, :] <= qi_local[:, None]) & (qi_local[:, None] < next_le[None, :])
        sc = tl.where(vis_in, sc, -float("inf"))
        mn = tl.maximum(m, tl.max(sc, 1))
        alpha = tl.exp(m - mn)
        w = tl.where(vis_in, tl.exp(sc - mn[:, None]), 0.0)
        vt = tl.load(kv + k_off[:, None] + D + d_offs[None, :], mask=k_ok[:, None], other=0.0)
        acc = acc * alpha[:, None] + tl.dot(w.to(vt.dtype), vt)
        l = l * alpha + tl.sum(w, 1)
        res = acc / tl.where(live, l, 1.0)[:, None]
        tl.store(out + t[:, None] * o_t + h[:, None] * o_h + d_offs[None, :], res.to(out.dtype.element_ty), mask=live[:, None])


def dfs_compact_single_tile(
    q: torch.Tensor,
    kv_cache: torch.Tensor,
    block_table: torch.Tensor,
    depths: torch.Tensor,
    cu: torch.Tensor,
    start: torch.Tensor,
    out: torch.Tensor,
    scale: float,
    most: int,
    *,
    anc_table: torch.Tensor | None = None,
    parents: torch.Tensor | None = None,
    bq: int = 16,
    bk_pref: int = 128,
    single_tile: bool = True,
    max_gs: int = 4,
    num_warps: int = 4,
) -> torch.Tensor:
    """Launch fused prefix + DFS-compact tree attention in a single kernel."""
    T, H, D = q.shape
    _, KVH, BS, _ = kv_cache.shape
    GQ = H // KVH
    GS = min(triton.next_power_of_2(GQ), max_gs)
    NS = math.ceil(GQ / GS)
    B = cu.shape[0] - 1
    num_groups = math.ceil(most / bq)
    use_anc = anc_table is not None
    if single_tile:
        assert use_anc, "single_tile=True requires anc_table"
    max_anc = anc_table.shape[2] if use_anc else 0
    max_groups = anc_table.shape[1] if use_anc else num_groups
    dummy_anc = anc_table if use_anc else depths
    dummy_p = parents if not use_anc else depths
    _dfs_compact_single_tile_kernel[(B, KVH * NS, num_groups)](
        q, kv_cache, block_table, depths, dummy_p, dummy_anc, cu, start, out, scale,
        block_table.stride(0), kv_cache.stride(0), kv_cache.stride(1), kv_cache.stride(2),
        q.stride(0), q.stride(1), out.stride(0), out.stride(1),
        MAX_GROUPS=max_groups, MAX_ANC=max(max_anc, 1),
        GQ=GQ, GS=GS, NS=NS, D=D, BS=BS, BQ=bq, BK_PREF=bk_pref,
        SINGLE_TILE_PREF_TREE=single_tile, USE_ANC_TABLE=use_anc,
        num_warps=num_warps,
    )
    return out


# ---------------------------------------------------------------------------
# Sliding-Window DFS-Compact Kernel (Gemma 4 E2B D=256)
# ---------------------------------------------------------------------------

@triton.jit
def _dfs_compact_tree_window_kernel(
    q, kv, bt, depths, anc_table, parents_ptr, cu, start, out, scale, window,
    bt_stride, kv_b, kv_h, kv_n, q_t, q_h, o_t, o_h,
    MAX_GROUPS: tl.constexpr,
    MAX_ANC: tl.constexpr,
    GQ: tl.constexpr,
    GS: tl.constexpr,
    NS: tl.constexpr,
    D: tl.constexpr,
    BS: tl.constexpr,
    BQ: tl.constexpr,
    BK_PREF: tl.constexpr,
    BK_ANC: tl.constexpr,
    USE_ANC_TABLE: tl.constexpr,
):
    """Exact sliding-window tree attention using DFS depths (O(1) lower bound!).

    Replaces Spancast `_tree_window`'s unrolled NW*32 bitmask popcount and dense
    tree traversal with a single depth load and compacted strict-ancestor traversal.
    """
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
    qi_local = row // GS
    jh = sub * GS + (row % GS)
    h = g * GQ + jh
    i = s + qi_local
    live = (i < n) & (jh < GQ)
    t = c0 + i

    d_grp, a_grp, next_le = _compute_dfs_group_meta(depths, c0, s, n, BQ)
    qi_eq = qi_local[:, None] == tl.arange(0, BQ)[None, :]
    d_row = tl.sum(tl.where(qi_eq, d_grp[None, :], 0), axis=1)
    a_row = tl.sum(tl.where(qi_eq, a_grp[None, :], 0), axis=1)
    d_s = tl.load(depths + c0 + s)

    # Exact sliding-window lower bound per query: s0 + (depth(i) + 1) - window
    # (Matches Spancast _tree_window where `bits == depth(i) + 1`!)
    lb = tl.maximum(s0 + d_row + 1 - window, 0)
    lo = tl.min(tl.where(live, lb, s0)) // BK_PREF * BK_PREF

    d_offs = tl.arange(0, D)
    qt = tl.load(q + t[:, None] * q_t + h[:, None] * q_h + d_offs[None, :], mask=live[:, None], other=0.0)
    m = tl.full((R,), -1e30, tl.float32)
    l = tl.zeros((R,), tl.float32)
    acc = tl.zeros((R, D), tl.float32)

    # 1. Sliding prefix window [lo, s0)
    for k0 in range(lo, s0, BK_PREF):
        p = k0 + tl.arange(0, BK_PREF)
        ok = p < s0
        off = (
            tl.load(bt + r * bt_stride + p // BS, mask=ok, other=0).to(tl.int64) * kv_b
            + g * kv_h
            + (p % BS) * kv_n
        )
        kt = tl.load(kv + off[:, None] + d_offs[None, :], mask=ok[:, None], other=0.0)
        sc = tl.dot(qt, tl.trans(kt)) * scale
        vis = live[:, None] & ok[None, :] & (p[None, :] >= lb[:, None])
        sc = tl.where(vis, sc, -float("inf"))
        mn = tl.maximum(m, tl.max(sc, 1))
        alpha = tl.exp(m - mn)
        w = tl.where(vis, tl.exp(sc - mn[:, None]), 0.0)
        vt = tl.load(kv + off[:, None] + D + d_offs[None, :], mask=ok[:, None], other=0.0)
        acc = acc * alpha[:, None] + tl.dot(w.to(vt.dtype), vt)
        l = l * alpha + tl.sum(w, 1)
        m = mn

    # 2. Strict ancestors (exact window distance for query i to ancestor at depth d_a is d_i - d_a < window)
    if USE_ANC_TABLE:
        anc_base = anc_table + (r * MAX_GROUPS + b_idx) * MAX_ANC
        for a0 in range(0, d_s, BK_ANC):
            ak = a0 + tl.arange(0, BK_ANC)
            a_ok = ak < d_s
            anc_local = tl.load(anc_base + ak, mask=a_ok, other=0)
            a_p = s0 + anc_local
            a_off = (
                tl.load(bt + r * bt_stride + a_p // BS, mask=a_ok, other=0).to(tl.int64) * kv_b
                + g * kv_h
                + (a_p % BS) * kv_n
            )
            kt = tl.load(kv + a_off[:, None] + d_offs[None, :], mask=a_ok[:, None], other=0.0)
            sc = tl.dot(qt, tl.trans(kt)) * scale
            vis_a = live[:, None] & a_ok[None, :] & (ak[None, :] < a_row[:, None]) & ((d_row[:, None] - ak[None, :]) < window)
            sc = tl.where(vis_a, sc, -float("inf"))
            mn = tl.maximum(m, tl.max(sc, 1))
            alpha = tl.exp(m - mn)
            w = tl.where(vis_a, tl.exp(sc - mn[:, None]), 0.0)
            vt = tl.load(kv + a_off[:, None] + D + d_offs[None, :], mask=a_ok[:, None], other=0.0)
            acc = acc * alpha[:, None] + tl.dot(w.to(vt.dtype), vt)
            l = l * alpha + tl.sum(w, 1)
            m = mn
    else:
        cur = tl.load(parents_ptr + c0 + s)
        d_cur = d_s - 1
        while d_cur >= 0:
            ap_w = s0 + cur
            aoff_w = tl.load(bt + r * bt_stride + ap_w // BS).to(tl.int64) * kv_b + g * kv_h + (ap_w % BS) * kv_n
            kv_k = tl.load(kv + aoff_w + d_offs).to(tl.float32)
            sc_w = tl.sum(qt.to(tl.float32) * kv_k[None, :], axis=1) * scale
            vis_aw = live & (d_cur < a_row) & ((d_row - d_cur) < window)
            sc_w = tl.where(vis_aw, sc_w, -float("inf"))
            mn_w = tl.maximum(m, sc_w)
            alpha_w = tl.exp(m - mn_w)
            w_w = tl.where(vis_aw, tl.exp(sc_w - mn_w), 0.0)
            kv_v = tl.load(kv + aoff_w + D + d_offs).to(tl.float32)
            acc = acc * alpha_w[:, None] + w_w[:, None] * kv_v[None, :]
            l = l * alpha_w + w_w
            m = mn_w
            cur = tl.load(parents_ptr + c0 + cur)
            d_cur -= 1

    # 3. In-group consecutive keys {s .. s + BQ - 1}
    kj = tl.arange(0, BQ)
    k_local = s + kj
    k_ok = k_local < n
    k_p = s0 + k_local
    k_off = (
        tl.load(bt + r * bt_stride + k_p // BS, mask=k_ok, other=0).to(tl.int64) * kv_b
        + g * kv_h
        + (k_p % BS) * kv_n
    )
    kt = tl.load(kv + k_off[:, None] + d_offs[None, :], mask=k_ok[:, None], other=0.0)
    sc = tl.dot(qt, tl.trans(kt)) * scale
    vis_in = (
        live[:, None]
        & k_ok[None, :]
        & (kj[None, :] <= qi_local[:, None])
        & (qi_local[:, None] < next_le[None, :])
        & ((d_row[:, None] - d_grp[None, :]) < window)
    )
    sc = tl.where(vis_in, sc, -float("inf"))
    mn = tl.maximum(m, tl.max(sc, 1))
    alpha = tl.exp(m - mn)
    w = tl.where(vis_in, tl.exp(sc - mn[:, None]), 0.0)
    vt = tl.load(kv + k_off[:, None] + D + d_offs[None, :], mask=k_ok[:, None], other=0.0)
    acc = acc * alpha[:, None] + tl.dot(w.to(vt.dtype), vt)
    l = l * alpha + tl.sum(w, 1)

    res = acc / tl.where(live, l, 1.0)[:, None]
    tl.store(out + t[:, None] * o_t + h[:, None] * o_h + d_offs[None, :], res.to(out.dtype.element_ty), mask=live[:, None])


def dfs_compact_tree_window(
    q: torch.Tensor,
    kv_cache: torch.Tensor,
    block_table: torch.Tensor,
    depths: torch.Tensor,
    cu: torch.Tensor,
    start: torch.Tensor,
    out: torch.Tensor,
    scale: float,
    most: int,
    window: int,
    *,
    anc_table: torch.Tensor | None = None,
    parents: torch.Tensor | None = None,
    bq: int = 16,
    bk_pref: int = 32,
    bk_anc: int = 16,
    max_gs: int = 4,
    num_warps: int = 4,
) -> torch.Tensor:
    T, H, D = q.shape
    _, KVH, BS, _ = kv_cache.shape
    GQ = H // KVH
    GS = min(triton.next_power_of_2(GQ), max_gs)
    NS = math.ceil(GQ / GS)
    B = cu.shape[0] - 1
    num_groups = math.ceil(most / bq)
    use_anc = anc_table is not None
    max_anc = anc_table.shape[2] if use_anc else 0
    max_groups = anc_table.shape[1] if use_anc else num_groups
    dummy_anc = anc_table if use_anc else depths
    dummy_p = parents if not use_anc else depths
    _dfs_compact_tree_window_kernel[(B, KVH * NS, num_groups)](
        q, kv_cache, block_table, depths, dummy_anc, dummy_p, cu, start, out, scale, window,
        block_table.stride(0), kv_cache.stride(0), kv_cache.stride(1), kv_cache.stride(2),
        q.stride(0), q.stride(1), out.stride(0), out.stride(1),
        MAX_GROUPS=max_groups, MAX_ANC=max(max_anc, 1),
        GQ=GQ, GS=GS, NS=NS, D=D, BS=BS, BQ=bq, BK_PREF=bk_pref, BK_ANC=bk_anc,
        USE_ANC_TABLE=use_anc, num_warps=num_warps,
    )
    return out


# ---------------------------------------------------------------------------
# Zero-Scatter Contiguous Single-Tile Kernel (Apples-to-Apples vs SDPA)
# ---------------------------------------------------------------------------

@triton.jit
def _dfs_compact_single_tile_contig_kernel(
    q, k_pref, v_pref, k_tree, v_tree, depths, anc_table, cu, start, out, scale,
    kp_b, kp_h, kp_s, vp_b, vp_h, vp_s,
    kt_t, kt_h, vt_t, vt_h, q_t, q_h, o_t, o_h,
    MAX_GROUPS: tl.constexpr, MAX_ANC: tl.constexpr,
    GQ: tl.constexpr, GS: tl.constexpr, NS: tl.constexpr,
    D: tl.constexpr, BQ: tl.constexpr, BK_PREF: tl.constexpr,
):
    """Single-tile fused prefix+tree reading directly from contiguous prefix [B,HKV,P,D]
    and live tree [T,HKV,D] — zero paged KV indirection, zero per-layer scatter copy."""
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
    qi_local = row // GS
    jh = sub * GS + (row % GS)
    h = g * GQ + jh
    i = s + qi_local
    live = (i < n) & (jh < GQ)
    t = c0 + i

    d_grp, a_grp, next_le = _compute_dfs_group_meta(depths, c0, s, n, BQ)
    a_row = tl.sum(tl.where(qi_local[:, None] == tl.arange(0, BQ)[None, :], a_grp[None, :], 0), axis=1)
    d_s = tl.load(depths + c0 + s)

    d_offs = tl.arange(0, D)
    qt = tl.load(q + t[:, None] * q_t + h[:, None] * q_h + d_offs[None, :], mask=live[:, None], other=0.0)

    col = tl.arange(0, BK_PREF)
    is_pref = col < s0
    anc_idx = col - s0
    is_anc = (col >= s0) & (anc_idx < d_s)
    in_idx = col - (s0 + d_s)
    is_in = (col >= s0 + d_s) & (in_idx < BQ) & ((s + in_idx) < n)

    anc_base = anc_table + (r * MAX_GROUPS + b_idx) * MAX_ANC
    anc_local = tl.load(anc_base + tl.where(is_anc, anc_idx, 0), mask=is_anc, other=0)
    tree_local = tl.where(is_anc, anc_local, s + tl.maximum(in_idx, 0))
    tree_ok = is_anc | is_in
    tree_pos = c0 + tree_local

    # Direct contiguous loads (no page table, no scatter!)
    kp = tl.load(k_pref + r * kp_b + g * kp_h + col[:, None] * kp_s + d_offs[None, :], mask=is_pref[:, None], other=0.0)
    kt_l = tl.load(k_tree + tree_pos[:, None] * kt_t + g * kt_h + d_offs[None, :], mask=tree_ok[:, None], other=0.0)
    kt = tl.where(is_pref[:, None], kp, kt_l)

    sc = tl.dot(qt, tl.trans(kt)) * scale
    in_clamped = tl.maximum(tl.minimum(in_idx, BQ - 1), 0)
    nl_col = tl.sum(tl.where(in_clamped[:, None] == tl.arange(0, BQ)[None, :], next_le[None, :], 0), axis=1)
    vis = live[:, None] & (
        is_pref[None, :]
        | (is_anc[None, :] & (anc_idx[None, :] < a_row[:, None]))
        | (is_in[None, :] & (in_idx[None, :] <= qi_local[:, None]) & (qi_local[:, None] < nl_col[None, :]))
    )
    sc = tl.where(vis, sc, -float("inf"))
    mn = tl.max(sc, axis=1)
    w = tl.where(vis, tl.exp(sc - mn[:, None]), 0.0)
    l = tl.sum(w, axis=1)

    vp = tl.load(v_pref + r * vp_b + g * vp_h + col[:, None] * vp_s + d_offs[None, :], mask=is_pref[:, None], other=0.0)
    vt_l = tl.load(v_tree + tree_pos[:, None] * vt_t + g * vt_h + d_offs[None, :], mask=tree_ok[:, None], other=0.0)
    vt = tl.where(is_pref[:, None], vp, vt_l)
    acc = tl.dot(w.to(vt.dtype), vt)
    res = acc / tl.where(live, l, 1.0)[:, None]
    tl.store(out + t[:, None] * o_t + h[:, None] * o_h + d_offs[None, :], res.to(out.dtype.element_ty), mask=live[:, None])


def dfs_compact_single_tile_contig(
    q: torch.Tensor,
    k_pref: torch.Tensor,
    v_pref: torch.Tensor,
    k_tree: torch.Tensor,
    v_tree: torch.Tensor,
    depths: torch.Tensor,
    anc_table: torch.Tensor,
    cu: torch.Tensor,
    start: torch.Tensor,
    out: torch.Tensor,
    scale: float,
    most: int,
    *,
    bq: int = 16,
    bk_pref: int = 128,
    max_gs: int = 4,
    num_warps: int = 4,
) -> torch.Tensor:
    T, H, D = q.shape
    B, HKV, _, _ = k_pref.shape
    GQ = H // HKV
    GS = min(triton.next_power_of_2(GQ), max_gs)
    NS = math.ceil(GQ / GS)
    _dfs_compact_single_tile_contig_kernel[(B, HKV * NS, math.ceil(most / bq))](
        q, k_pref, v_pref, k_tree, v_tree, depths, anc_table, cu, start, out, scale,
        k_pref.stride(0), k_pref.stride(1), k_pref.stride(2),
        v_pref.stride(0), v_pref.stride(1), v_pref.stride(2),
        k_tree.stride(0), k_tree.stride(1), v_tree.stride(0), v_tree.stride(1),
        q.stride(0), q.stride(1), out.stride(0), out.stride(1),
        MAX_GROUPS=anc_table.shape[1], MAX_ANC=anc_table.shape[2],
        GQ=GQ, GS=GS, NS=NS, D=D, BQ=bq, BK_PREF=bk_pref, num_warps=num_warps,
    )
    return out
