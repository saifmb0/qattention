"""Comprehensive FP64-reference correctness suite for `src/journal_v2/` CUDA metadata & Triton v3 kernels."""
from __future__ import annotations

import math

import numpy as np
import pytest
import torch

from src.journal_v2.kernels_v3 import dfs_compact_v3, grouped_walk_v3, orig_qattn_v3, prefix_lse_v3
from src.journal_v2.meta_cuda import (
    MetaWorkspace,
    build_anc_table_cuda,
    build_orig_qattn_meta_dfs_cuda,
    build_orig_qattn_meta_general_cuda,
    build_orig_qattn_nocomp_meta_cuda,
    build_sdpa_mask_cuda,
    build_spancast_bitmask_cuda,
)
from src.journal_v2.synthetic_trees import generate_batch_trees, generate_tree


def _fp64_tree_attn_ref(
    q: torch.Tensor, kp: torch.Tensor, vp: torch.Tensor,
    kt: torch.Tensor, vt: torch.Tensor, par_np: np.ndarray,
) -> torch.Tensor:
    """Independent FP64 dense attention reference (zero shared code with kernels or CUDA builders)."""
    B, N, HQ, D = q.shape
    HKV = kt.shape[2]
    P = kp.shape[2]
    gqa = HQ // HKV
    scale = D ** -0.5
    qf = q.double().permute(0, 2, 1, 3)            # [B, HQ, N, D]
    kpf = kp.double().repeat_interleave(gqa, 1)    # [B, HQ, P, D]
    vpf = vp.double().repeat_interleave(gqa, 1)
    ktf = kt.double().permute(0, 2, 1, 3).repeat_interleave(gqa, 1)
    vtf = vt.double().permute(0, 2, 1, 3).repeat_interleave(gqa, 1)
    k_all = torch.cat([kpf, ktf], dim=2)
    v_all = torch.cat([vpf, vtf], dim=2)
    mask = np.zeros((B, 1, N, P + N), dtype=bool)
    mask[:, :, :, :P] = True
    for b in range(B):
        for i in range(N):
            cur = i
            while True:
                mask[b, 0, i, P + cur] = True
                if cur == 0:
                    break
                cur = int(par_np[b, cur])
    mt = torch.from_numpy(mask).to(q.device)
    sc = torch.matmul(qf, k_all.transpose(-1, -2)) * scale
    sc = sc.masked_fill(~mt, -float("inf"))
    w = torch.softmax(sc, dim=-1)
    out = torch.matmul(w, v_all)
    return out.permute(0, 2, 1, 3)


def _check_all_kernels(
    B: int, N: int, P: int, HQ: int, HKV: int, D: int, dtype: torch.dtype,
    par_np: np.ndarray, dep_np: np.ndarray, *, order: str = "dfs", cap: int = 128,
    expect_overflow: bool = False, seed: int = 123,
):
    prev_mm, prev_cn = torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    try:
        dev = torch.device("cuda")
        gen = torch.Generator(device=dev).manual_seed(seed)
        q = torch.randn((B, N, HQ, D), device=dev, dtype=dtype, generator=gen) * 0.2
        kp = torch.randn((B, HKV, max(P, 0), D), device=dev, dtype=dtype, generator=gen) * 0.2
        vp = torch.randn((B, HKV, max(P, 0), D), device=dev, dtype=dtype, generator=gen) * 0.2
        kt = torch.randn((B, N, HKV, D), device=dev, dtype=dtype, generator=gen) * 0.2
        vt = torch.randn((B, N, HKV, D), device=dev, dtype=dtype, generator=gen) * 0.2
        scale = D ** -0.5
        par_t = torch.from_numpy(par_np).to(dev, dtype=torch.int32).contiguous()
        dep_t = torch.from_numpy(dep_np).to(dev, dtype=torch.int32).contiguous()
        max_d = int(dep_np.max())
        ref = _fp64_tree_attn_ref(q, kp, vp, kt, vt, par_np)
        tol = {torch.float32: 1e-4, torch.float16: 3e-3, torch.bfloat16: 2.5e-2}[dtype]

        # Symmetric CUDA mask builders
        sdpa_m = build_sdpa_mask_cuda(par_t, P)
        expected_m = np.zeros((B, 1, N, P + N), dtype=bool)
        expected_m[:, :, :, :P] = True
        for b in range(B):
            for i in range(N):
                c = i
                while True:
                    expected_m[b, 0, i, P + c] = True
                    if c == 0:
                        break
                    c = int(par_np[b, c])
        assert np.array_equal(sdpa_m.cpu().numpy(), expected_m), "build_sdpa_mask_cuda mismatch"
        sp_m = build_spancast_bitmask_cuda(par_t).cpu().numpy().reshape(B, N, -1)
        for b in range(B):
            for i in range(N):
                for j in range(N):
                    got = bool((sp_m[b, i, j >> 5] >> (j & 31)) & 1)
                    assert got == expected_m[b, 0, i, P + j], "build_spancast_bitmask_cuda mismatch"

        out = torch.empty_like(q)
        o1 = torch.empty_like(q)
        lse1 = torch.empty((B, N, HQ), dtype=torch.float32, device=dev)
        prefix_lse_v3(q, kp, vp, o1, lse1, scale)

        # 1. Grouped Walk (fused & split)
        for fp in (True, False):
            grouped_walk_v3(q, kp, vp, kt, vt, par_t, out, scale, fused_prefix=fp, o1=o1, lse1=lse1, max_depth=max_d)
            err = float((out.double() - ref).abs().max().item())
            assert err < tol, f"gw_v3 fp={fp} D={D} {dtype} order={order} err={err:.3e} >= {tol}"

        # 2. DFS Compact (fused, split, tiled_anc=True/False) when DFS-ordered
        if order == "dfs":
            ws = MetaWorkspace(dev)
            anc = build_anc_table_cuda(par_t, dep_t, bq=16, max_anc=max(1, max_d), ws=ws)
            for fp in (True, False):
                for ta in (False, True):
                    dfs_compact_v3(q, kp, vp, kt, vt, dep_t, anc, out, scale, fused_prefix=fp, o1=o1, lse1=lse1, tiled_anc=ta)
                    err = float((out.double() - ref).abs().max().item())
                    assert err < tol, f"dfs_v3 fp={fp} ta={ta} D={D} {dtype} err={err:.3e} >= {tol}"

        # 3. Bitmap Compaction (`orig_qattn_v3` DFS & general CUDA builders)
        gh_test = 1 if (D >= 128 and dtype == torch.float32) or D >= 256 else min(4, 1 << ((HQ // HKV).bit_length() - 1))
        if (HQ // HKV) % gh_test != 0:
            gh_test = 1
        if order == "dfs":
            keys, bits, lens, ov = build_orig_qattn_meta_dfs_cuda(par_t, dep_t, bq=16, gh=gh_test, cap=cap)
        else:
            keys, bits, lens, ov = build_orig_qattn_meta_general_cuda(par_t, bq=16, gh=gh_test, cap=cap)
        ov_flag = int(ov.item())
        if expect_overflow:
            assert ov_flag != 0, "expected overflow flag to be set!"
            return
        assert ov_flag == 0, f"unexpected overflow on N={N} d={max_d} order={order} cap={cap}"
        for fp in (True, False):
            orig_qattn_v3(q, kp, vp, kt, vt, keys, bits, lens, out, scale, fused_prefix=fp, o1=o1, lse1=lse1, gh=gh_test)
            err = float((out.double() - ref).abs().max().item())
            assert err < tol, f"orig_v3 fp={fp} gh={gh_test} D={D} {dtype} order={order} err={err:.3e} >= {tol}"

        # Also verify general CUDA builder matches DFS trees identically!
        if order == "dfs" and N <= 128:
            kg, bg, lg, ovg = build_orig_qattn_meta_general_cuda(par_t, bq=16, gh=gh_test, cap=cap)
            assert int(ovg.item()) == 0
            orig_qattn_v3(q, kp, vp, kt, vt, kg, bg, lg, out, scale, fused_prefix=True, gh=gh_test)
            err = float((out.double() - ref).abs().max().item())
            assert err < tol, f"orig_v3 general_cuda err={err:.3e}"

        # Also verify nocomp control on small trees
        if N <= 64:
            kn, bn, ln = build_orig_qattn_nocomp_meta_cuda(par_t, bq=16, gh=gh_test)
            orig_qattn_v3(q, kp, vp, kt, vt, kn, bn, ln, out, scale, fused_prefix=True, gh=gh_test)
            err = float((out.double() - ref).abs().max().item())
            assert err < tol, f"orig_v3 nocomp err={err:.3e}"
    finally:
        torch.backends.cuda.matmul.allow_tf32 = prev_mm
        torch.backends.cudnn.allow_tf32 = prev_cn


@pytest.mark.parametrize("D", [16, 32, 64, 80, 96, 128, 160, 192, 256, 512])
def test_all_head_dims_fp32_and_bf16(D: int):
    par, dep, _ = generate_tree("balanced", 45, topo_seed=7, branching=3, order="dfs")
    _check_all_kernels(2, 45, 32, 4, 2, D, torch.float32, np.tile(par, (2, 1)), np.tile(dep, (2, 1)))
    _check_all_kernels(2, 45, 32, 4, 2, D, torch.bfloat16, np.tile(par, (2, 1)), np.tile(dep, (2, 1)))


def test_fp16_and_gqa_ratios_and_mqa():
    par, dep, _ = generate_tree("random_recursive", 50, topo_seed=11, max_depth=8, order="dfs")
    for hq, hkv in [(4, 4), (4, 2), (8, 2), (8, 1), (16, 1)]:
        _check_all_kernels(2, 50, 48, hq, hkv, 64, torch.float16, np.tile(par, (2, 1)), np.tile(dep, (2, 1)))


@pytest.mark.parametrize("case", ["singleton", "n17", "p0", "p1", "star", "chain_d63", "chain_d255_overflow"])
def test_boundary_topologies(case: str):
    if case == "singleton":
        par, dep, _ = generate_tree("balanced", 1, topo_seed=1, order="dfs")
        _check_all_kernels(2, 1, 16, 4, 4, 32, torch.float32, np.tile(par, (2, 1)), np.tile(dep, (2, 1)))
    elif case == "n17":
        par, dep, _ = generate_tree("skewed", 17, topo_seed=2, max_depth=6, order="dfs")
        _check_all_kernels(3, 17, 33, 8, 2, 32, torch.float32, np.tile(par, (3, 1)), np.tile(dep, (3, 1)))
    elif case == "p0":
        par, dep, _ = generate_tree("balanced", 33, topo_seed=3, branching=2, order="dfs")
        _check_all_kernels(2, 33, 0, 4, 2, 64, torch.float32, np.tile(par, (2, 1)), np.tile(dep, (2, 1)))
    elif case == "p1":
        par, dep, _ = generate_tree("balanced", 33, topo_seed=4, branching=2, order="dfs")
        _check_all_kernels(2, 33, 1, 4, 2, 64, torch.float32, np.tile(par, (2, 1)), np.tile(dep, (2, 1)))
    elif case == "star":
        par, dep, _ = generate_tree("star", 64, topo_seed=5, order="dfs")
        _check_all_kernels(2, 64, 32, 8, 4, 32, torch.float32, np.tile(par, (2, 1)), np.tile(dep, (2, 1)))
    elif case == "chain_d63":
        par, dep, _ = generate_tree("chain", 64, topo_seed=6, order="dfs")
        _check_all_kernels(2, 64, 32, 4, 4, 32, torch.float32, np.tile(par, (2, 1)), np.tile(dep, (2, 1)), cap=128)
    elif case == "chain_d255_overflow":
        par, dep, _ = generate_tree("chain", 256, topo_seed=8, order="dfs")
        _check_all_kernels(1, 256, 32, 4, 4, 32, torch.float32, par[None, :], dep[None, :], cap=128, expect_overflow=True)


@pytest.mark.parametrize("order", ["bfs", "random"])
def test_non_dfs_orders_and_heterogeneous_batch(order: str):
    p_np, d_np, _ = generate_batch_trees("random_recursive", 4, 48, topo_seed=19, heterogeneous=True, order=order)
    _check_all_kernels(4, 48, 32, 8, 2, 64, torch.float32, p_np, d_np, order=order, cap=128)


def test_heterogeneous_dfs_batch():
    p_np, d_np, _ = generate_batch_trees("random_recursive", 4, 60, topo_seed=23, heterogeneous=True, order="dfs")
    _check_all_kernels(4, 60, 48, 8, 2, 64, torch.float32, p_np, d_np, order="dfs", cap=128)
