"""Revision 4 five-session shared-prefix (P>0) specialized-baseline benchmark on local RTX 4000 Ada.

Resolves the FlashMask preparation asymmetry by benchmarking single-launch GPU-resident CUDA C++
FlashMask index builders (`flashmask_fa2_native_gpu_prep`, `flashmask_fa2_split_gpu_prep`) using
zero-copy pre-wrapped Paddle DLPack workspaces on the shared CUDA stream, while preserving CPU-built
FlashMask as an explicit control (`*_cpu_prep`) and including DFS Compact in both suites.

Measures CUDA-event and synchronized host-wall timings SEPARATELY and DIRECTLY (never adding
cross-boundary measurements):
  - prep_event, prep_host          (null for CPU-only builders)
  - exec_event, exec_host          (prebuilt metadata)
  - total_event, total_host        (single bracket around exec(prep()); null event for CPU builders)

Modes:
  --mode attn-session --session-id {0..4}
  --mode verify-session --session-id {0..4}
  --mode merge
"""
from __future__ import annotations

import argparse
import gc
import io
import json
import math
import sys
import time
from contextlib import redirect_stdout
from pathlib import Path
from types import SimpleNamespace
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
sys.path.insert(0, str(Path(__file__).resolve().parents[3] / ".cache/upstream/Spancast/integrations"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from src.pragmatic.env_utils import append_jsonl, configure_safe_env, provenance_dict

configure_safe_env()

import numpy as np
import paddle
import torch
import torch.nn.functional as F
import triton

from flashmask_meta_cuda import (
    FlashMaskMetaWorkspace,
    build_flashmask_1ch_cuda,
    build_flashmask_1ch_cuda_from_parents,
    build_flashmask_2ch_cuda,
    build_flashmask_2ch_cuda_from_parents,
)
from scripts.pragmatic.stage4_exp2_closed_loop_spec import _apply_rope_ll
from src.journal_v2.kernels_v3 import dfs_compact_v3, grouped_walk_v3, orig_qattn_v3, prefix_lse_v3
from src.journal_v2.meta_cuda import (
    MetaWorkspace,
    build_anc_table_cuda,
    build_orig_qattn_meta_dfs_cuda,
    build_sdpa_mask_cuda,
    build_spancast_bitmask_cuda,
)
from src.journal_v2.stats_and_telemetry import capture_gpu_telemetry
from src.mlsys_binflash_control_v6 import derivative as bf_deriv, mask_for as bf_mask_for, release as bf_release
from src.mlsys_fasttree_control_v2 import CONFIGS as FT_CFGS, lse_reducer as ft_lse_reducer, preparation as ft_preparation, release as ft_release
from src.mlsys_fasttree_forest_control_v2 import mapped_forest as ft_mapped_forest
from src.mlsys_tree_order import dfs_order
from src.pragmatic.kernels.baselines import spancast_dense_tree_part
from src.ragged_attn import _fused_lse_merge_kernel

DATA_DIR = Path("paper/clustercomputing_r4/data")
PROTO_PATH = DATA_DIR / "r4_flashmask_gpu_protocol.json"
OUT_JSON = DATA_DIR / "specialized_r4_results.json"
REPLAY_PATH = Path(".cache/artifacts/final_confirmation/smollm3_fixed_steps.json")

HQ, HKV, D, P_ATTN, L_ATTN = 16, 4, 128, 512, 36
SCALE = 1.0 / math.sqrt(D)
FASTTREE_CFG = "small_static"

ALL_BACKENDS = [
    "ours_orig_qattn_fused_v3",
    "ours_gw_fused_v3",
    "ours_dfs_fused_v3",
    "flashmask_fa2_native_gpu_prep",
    "flashmask_fa2_native_cpu_prep",
    "flashmask_fa2_split_gpu_prep",
    "flashmask_fa2_split_cpu_prep",
    "rel_spancast_cuda_mask",
    "fasttree_split",
    "binflash_split_gqa",
    "rel_sdpa_cuda_mask",
]

GPU_PREP_BACKENDS = {
    "ours_orig_qattn_fused_v3",
    "ours_gw_fused_v3",
    "ours_dfs_fused_v3",
    "flashmask_fa2_native_gpu_prep",
    "flashmask_fa2_split_gpu_prep",
    "rel_spancast_cuda_mask",
    "rel_sdpa_cuda_mask",
}

QATTN_MEMBERS = ["ours_gw_fused_v3", "ours_dfs_fused_v3", "ours_orig_qattn_fused_v3"]


def _compute_depths(parents_2d: list[list[int]]) -> list[list[int]]:
    out = []
    for par in parents_2d:
        dp = [0] * len(par)
        for i in range(1, len(par)):
            dp[i] = dp[par[i]] + 1
        out.append(dp)
    return out


def _pad_het_parents(trees_list: list[dict[str, Any]]) -> tuple[list[list[int]], list[int]]:
    real_ns = [int(t["actual_n"]) for t in trees_list]
    max_n = max(real_ns)
    out = []
    for t in trees_list:
        p = list(t["parents_dfs"])
        while len(p) < max_n:
            p.append(0)
        out.append(p)
    return out, real_ns


def _build_fm_1ch_cpu(parents_2d: list[list[int]], device: torch.device) -> tuple[torch.Tensor, paddle.Tensor]:
    B = len(parents_2d)
    N = len(parents_2d[0])
    arr = np.empty((B, 1, N, 1), dtype=np.int32)
    for b in range(B):
        o = dfs_order(parents_2d[b])
        for k, end in enumerate(o.subtree_end):
            arr[b, 0, k, 0] = end
    t = torch.from_numpy(arr).to(device=device, non_blocking=False)
    return t, paddle.utils.dlpack.from_dlpack(t)


def _build_fm_2ch_cpu(parents_2d: list[list[int]], P: int, device: torch.device) -> tuple[torch.Tensor, paddle.Tensor]:
    B = len(parents_2d)
    N = len(parents_2d[0])
    arr = np.empty((B, 1, P + N, 2), dtype=np.int32)
    arr[:, 0, :P, 0] = N
    arr[:, 0, :P, 1] = 0
    for b in range(B):
        o = dfs_order(parents_2d[b])
        for k, end in enumerate(o.subtree_end):
            arr[b, 0, P + k, 0] = end
            arr[b, 0, P + k, 1] = k
    t = torch.from_numpy(arr).to(device=device, non_blocking=False)
    return t, paddle.utils.dlpack.from_dlpack(t)


def _fused_merge(o1: torch.Tensor, lse1: torch.Tensor, o2: torch.Tensor, lse2: torch.Tensor, out: torch.Tensor) -> None:
    n_pos = int(lse1.numel())
    _fused_lse_merge_kernel[(n_pos,)](lse1, lse2, o1, o2, out, n_pos, HEAD_DIM=D)


def _prep_fasttree(parents_2d: list[list[int]]) -> dict[str, Any]:
    B = len(parents_2d)
    N = len(parents_2d[0])
    ft_mod = ft_release()
    if B == 1:
        m = ft_preparation(parents_2d[0], HQ, HKV, D, setting=FASTTREE_CFG, device="cuda")
        return {"is_forest": False, "m": m, "n_tot": N}
    cfg = FT_CFGS[FASTTREE_CFG]
    nodes, pointers = ft_mapped_forest(parents_2d)
    params = ft_mod.FastTreeParams()
    params.set_values(0.66, 0.33, 0.1)
    params.set_q_tile_sizes(list(cfg["q_tiles"]))
    params.set_kv_tile_sizes(list(cfg["kv_tiles"]))
    params.set_kv_group_num(HQ // HKV)
    with redirect_stdout(io.StringIO()):
        aux, _ = ft_mod.fasttree_preparation(
            nodes, pointers, B * N, HQ, HKV, D, [1024, 128],
            list(cfg["threshold1"]), list(cfg["threshold2"]), params,
        )
    aux = list(aux)
    extra = max(0, max(params.TSKs) - 1 - 32)
    if extra:
        aux[0] = torch.cat((aux[0], torch.full((extra,), -1, device=aux[0].device, dtype=torch.int32)))
    m = SimpleNamespace(aux=aux, q_tiles=list(params.TSQs), kv_tiles=list(params.TSKs))
    return {"is_forest": True, "m": m, "n_tot": B * N}


def _prep_binflash(parents_2d: list[list[int]], device: torch.device) -> dict[str, Any]:
    mod = bf_release()
    B = len(parents_2d)
    N = len(parents_2d[0])
    padded = triton.cdiv(N, 128) * 128
    metas = []
    for b in range(B):
        mask = bf_mask_for(parents_2d[b], padded, device)
        ci, nf, nt, mp, bm, bn, packed = mod._dispatch_and_preprocess(mask, D)
        metas.append((mask, mp, ci, nf, nt, bm, bn, packed))
    return {"padded": padded, "metas": metas}


def _time_event_blocks(fn, *, warmup: int = 3, n_blocks: int = 5, min_reps: int = 2, max_reps: int = 40, target_ms: float = 10.0) -> float:
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    e0.record()
    fn()
    e1.record()
    torch.cuda.synchronize()
    one_ms = max(0.015, float(e0.elapsed_time(e1)))
    reps = max(min_reps, min(max_reps, int(math.ceil(target_ms / one_ms))))
    meds = []
    for _ in range(n_blocks):
        e0.record()
        for _ in range(reps):
            fn()
        e1.record()
        torch.cuda.synchronize()
        meds.append(float(e0.elapsed_time(e1)) * 1000.0 / reps)
    return float(np.median(meds))


def _time_host_wall(fn, *, warmup: int = 2, reps: int = 15) -> float:
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    ts = []
    for _ in range(reps):
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        fn()
        torch.cuda.synchronize()
        ts.append((time.perf_counter() - t0) * 1e6)
    return float(np.median(ts))


def mode_attn_session(session_id: int) -> None:
    proto = json.loads(PROTO_PATH.read_text())
    trees_by_id = {
        r["tree_id"]: r
        for r in (json.loads(l) for l in Path("results/final_confirmation/independent_spec_trees.jsonl").read_text().splitlines() if l.strip())
    }
    jl = DATA_DIR / f"_r4_attn_s{session_id}.jsonl"
    if jl.exists():
        jl.unlink()

    device = torch.device("cuda")
    dtype = torch.bfloat16
    ft_mod = ft_release()
    ft_red = ft_lse_reducer()
    bf_kern = bf_deriv()
    ws = MetaWorkspace(device)

    configs: list[tuple[str, list[list[int]], list[int]]] = []
    for lbl, tid in proto["smollm3_attention_benchmark"]["b1_tree_ids"].items():
        t = trees_by_id[tid]
        configs.append((lbl, [list(t["parents_dfs"])], [int(t["actual_n"])]))
    for lbl, tids in proto["smollm3_attention_benchmark"]["b4_heterogeneous_batches"].items():
        pars, real_ns = _pad_het_parents([trees_by_id[tid] for tid in tids])
        configs.append((lbl, pars, real_ns))

    rng = np.random.default_rng(77001 + session_id * 101)
    s = paddle.device.Stream()
    with paddle.device.stream_guard(s):
        p_ptr = paddle.device.current_stream().__cuda_stream__()[1]
        with torch.cuda.stream(torch.cuda.ExternalStream(p_ptr, device=0)):
            for cfg_idx, (lbl, parents_2d, real_ns) in enumerate(configs):
                B = len(parents_2d)
                N = len(parents_2d[0])
                depths_2d = _compute_depths(parents_2d)
                par_t = torch.tensor(parents_2d, device=device, dtype=torch.int32)
                dep_t = torch.tensor(depths_2d, device=device, dtype=torch.int32)
                pl_t = torch.full((B,), P_ATTN, device=device, dtype=torch.int32)
                cu_t = torch.arange(0, (B + 1) * N, N, device=device, dtype=torch.int32)

                # Pre-wrapped zero-copy FlashMask GPU workspace (created ONCE per config outside timing!)
                fm_ws = FlashMaskMetaWorkspace(B, P_ATTN + N, N, device=device)

                g = torch.Generator(device=device).manual_seed(91000 + cfg_idx)
                qs = [torch.randn((B, N, HQ, D), device=device, dtype=dtype, generator=g) for _ in range(L_ATTN)]
                kps = [torch.randn((B, HKV, P_ATTN, D), device=device, dtype=dtype, generator=g) for _ in range(L_ATTN)]
                vps = [torch.randn((B, HKV, P_ATTN, D), device=device, dtype=dtype, generator=g) for _ in range(L_ATTN)]
                kts = [torch.randn((B, N, HKV, D), device=device, dtype=dtype, generator=g) for _ in range(L_ATTN)]
                vts = [torch.randn((B, N, HKV, D), device=device, dtype=dtype, generator=g) for _ in range(L_ATTN)]

                out_buf = torch.empty((B, N, HQ, D), device=device, dtype=dtype)
                o1_buf = torch.empty((B, N, HQ, D), device=device, dtype=dtype)
                lse1_buf = torch.empty((B, N, HQ), device=device, dtype=torch.float32)
                o2_buf = torch.empty((B, N, HQ, D), device=device, dtype=dtype)
                lse2_buf = torch.empty((B, N, HQ), device=device, dtype=torch.float32)
                lse1_sc_buf = torch.empty((HQ, B * N), device=device, dtype=torch.float32)

                k_hnd = [torch.empty((B, HKV, P_ATTN + N, D), device=device, dtype=dtype) for _ in range(L_ATTN)]
                v_hnd = [torch.empty((B, HKV, P_ATTN + N, D), device=device, dtype=dtype) for _ in range(L_ATTN)]
                k_nhd = [torch.empty((B, P_ATTN + N, HKV, D), device=device, dtype=dtype) for _ in range(L_ATTN)]
                v_nhd = [torch.empty((B, P_ATTN + N, HKV, D), device=device, dtype=dtype) for _ in range(L_ATTN)]
                for li in range(L_ATTN):
                    k_hnd[li][:, :, :P_ATTN].copy_(kps[li])
                    v_hnd[li][:, :, :P_ATTN].copy_(vps[li])
                    k_nhd[li][:, :P_ATTN].copy_(kps[li].transpose(1, 2))
                    v_nhd[li][:, :P_ATTN].copy_(vps[li].transpose(1, 2))

                qs_p = [paddle.utils.dlpack.from_dlpack(x) for x in qs]
                k_nhd_p = [paddle.utils.dlpack.from_dlpack(x) for x in k_nhd]
                v_nhd_p = [paddle.utils.dlpack.from_dlpack(x) for x in v_nhd]
                kts_p = [paddle.utils.dlpack.from_dlpack(x) for x in kts]
                vts_p = [paddle.utils.dlpack.from_dlpack(x) for x in vts]

                bs = 16
                max_bpr = math.ceil((P_ATTN + N + 32) / bs)
                bt = torch.arange(B * max_bpr, device=device, dtype=torch.int32).view(B, max_bpr).contiguous()
                tp = torch.arange(P_ATTN, P_ATTN + N, device=device)
                blks_w = (tp // bs).long()
                inbs_w = (tp % bs).long()
                b_idx = torch.arange(B, device=device)[:, None]
                kv_paged = torch.zeros((B * max_bpr, HKV, bs, 2 * D), device=device, dtype=dtype)
                kv_p5 = kv_paged.view(B, max_bpr, HKV, bs, 2 * D)

                padded = triton.cdiv(N, 128) * 128
                bf_pq = torch.zeros((1, HQ, padded, D), device=device, dtype=dtype)
                bf_pk = torch.zeros((1, HKV, padded, D), device=device, dtype=dtype)
                bf_pv = torch.zeros((1, HKV, padded, D), device=device, dtype=dtype)
                bf_o = torch.empty_like(bf_pq)
                bf_lse = torch.empty((1, HQ, padded), device=device, dtype=torch.float32)

                # Diagnostic: parents-only GPU FlashMask builders
                fm2_par_ev = _time_event_blocks(lambda: build_flashmask_2ch_cuda_from_parents(par_t, P_ATTN, ws=fm_ws), warmup=5, n_blocks=5, min_reps=20, max_reps=100, target_ms=3.0)
                fm2_par_hw = _time_host_wall(lambda: build_flashmask_2ch_cuda_from_parents(par_t, P_ATTN, ws=fm_ws), warmup=5, reps=20)
                fm1_par_ev = _time_event_blocks(lambda: build_flashmask_1ch_cuda_from_parents(par_t, ws=fm_ws), warmup=5, n_blocks=5, min_reps=20, max_reps=100, target_ms=3.0)
                fm1_par_hw = _time_host_wall(lambda: build_flashmask_1ch_cuda_from_parents(par_t, ws=fm_ws), warmup=5, reps=20)

                order = list(ALL_BACKENDS)
                rng.shuffle(order)

                row_res: dict[str, Any] = {}
                for bk in order:
                    if bk == "ours_orig_qattn_fused_v3":
                        def prep():
                            return build_orig_qattn_meta_dfs_cuda(par_t, dep_t, bq=16, gh=4, cap=128, ws=ws)
                        m = prep()
                        def run_l(mm):
                            keys, bits, lens, _ = mm
                            for li in range(L_ATTN):
                                orig_qattn_v3(qs[li], kps[li], vps[li], kts[li], vts[li], keys, bits, lens, out_buf, SCALE, fused_prefix=True, gh=4, pref_lens=pl_t)
                    elif bk == "ours_gw_fused_v3":
                        def prep():
                            return par_t
                        m = prep()
                        def run_l(mm):
                            for li in range(L_ATTN):
                                grouped_walk_v3(qs[li], kps[li], vps[li], kts[li], vts[li], mm, out_buf, SCALE, fused_prefix=True, max_depth=128, pref_lens=pl_t)
                    elif bk == "ours_dfs_fused_v3":
                        def prep():
                            return build_anc_table_cuda(par_t, dep_t, bq=16, max_anc=128, ws=ws)
                        m = prep()
                        def run_l(mm):
                            for li in range(L_ATTN):
                                dfs_compact_v3(qs[li], kps[li], vps[li], kts[li], vts[li], dep_t, mm, out_buf, SCALE, fused_prefix=True, gh=4, pref_lens=pl_t)
                    elif bk == "rel_sdpa_cuda_mask":
                        def prep():
                            return build_sdpa_mask_cuda(par_t, P_ATTN, ws=ws)
                        m = prep()
                        def run_l(mm):
                            for li in range(L_ATTN):
                                k_hnd[li][:, :, P_ATTN:].copy_(kts[li].transpose(1, 2))
                                v_hnd[li][:, :, P_ATTN:].copy_(vts[li].transpose(1, 2))
                                o = F.scaled_dot_product_attention(qs[li].transpose(1, 2), k_hnd[li], v_hnd[li], attn_mask=mm, enable_gqa=True)
                                out_buf.copy_(o.transpose(1, 2))
                    elif bk == "rel_spancast_cuda_mask":
                        def prep():
                            return build_spancast_bitmask_cuda(par_t, ws=ws).view(B * N, -1)
                        m = prep()
                        def run_l(mm):
                            for li in range(L_ATTN):
                                prefix_lse_v3(qs[li], kps[li], vps[li], o1_buf, lse1_buf, SCALE, bq=16, bk=64, pref_lens=pl_t)
                                kv_p5[b_idx, blks_w[None, :], :, inbs_w[None, :], :D] = kts[li]
                                kv_p5[b_idx, blks_w[None, :], :, inbs_w[None, :], D:] = vts[li]
                                lse1_sc_buf.copy_(lse1_buf.view(B * N, HQ).transpose(0, 1))
                                spancast_dense_tree_part(
                                    qs[li].view(B * N, HQ, D), kv_paged, bt, mm, cu_t, pl_t,
                                    out_buf.view(B * N, HQ, D), SCALE, N,
                                    o1=o1_buf.view(B * N, HQ, D), lse1=lse1_sc_buf,
                                    bq=16, bk=32, max_gs=4,
                                )
                    elif bk in ("flashmask_fa2_native_gpu_prep", "flashmask_fa2_native_cpu_prep"):
                        if bk == "flashmask_fa2_native_gpu_prep":
                            def prep():
                                return build_flashmask_2ch_cuda(dep_t, P_ATTN, ws=fm_ws)
                        else:
                            def prep():
                                return _build_fm_2ch_cpu(parents_2d, P_ATTN, device)
                        m = prep()
                        def run_l(mm):
                            _, mp = mm
                            for li in range(L_ATTN):
                                k_nhd[li][:, P_ATTN:].copy_(kts[li])
                                v_nhd[li][:, P_ATTN:].copy_(vts[li])
                                _ = paddle.nn.functional.flashmask_attention(
                                    qs_p[li], k_nhd_p[li], v_nhd_p[li], mp,
                                    causal=False, dropout=0.0, return_softmax_lse=False, training=False,
                                )
                    elif bk in ("flashmask_fa2_split_gpu_prep", "flashmask_fa2_split_cpu_prep"):
                        if bk == "flashmask_fa2_split_gpu_prep":
                            def prep():
                                return build_flashmask_1ch_cuda(dep_t, ws=fm_ws)
                        else:
                            def prep():
                                return _build_fm_1ch_cpu(parents_2d, device)
                        m = prep()
                        def run_l(mm):
                            _, mp = mm
                            for li in range(L_ATTN):
                                prefix_lse_v3(qs[li], kps[li], vps[li], o1_buf, lse1_buf, SCALE, bq=16, bk=64, pref_lens=pl_t)
                                op, lp = paddle.nn.functional.flashmask_attention(
                                    qs_p[li], kts_p[li], vts_p[li], mp,
                                    causal=True, dropout=0.0, return_softmax_lse=True, training=False,
                                )
                                o2_t = torch.utils.dlpack.from_dlpack(op)
                                lse2_buf.copy_(torch.utils.dlpack.from_dlpack(lp)[:, :, :N].transpose(1, 2))
                                _fused_merge(o1_buf, lse1_buf, o2_t, lse2_buf, out_buf)
                    elif bk == "fasttree_split":
                        def prep():
                            return _prep_fasttree(parents_2d)
                        m = prep()
                        def run_l(mm):
                            mo = mm["m"]
                            aux = mo.aux
                            mid_o, mid_lse = aux[9:11]
                            ntot = mm["n_tot"]
                            for li in range(L_ATTN):
                                prefix_lse_v3(qs[li], kps[li], vps[li], o1_buf, lse1_buf, SCALE, bq=16, bk=64, pref_lens=pl_t)
                                qi = qs[li].view(ntot, HQ, D)
                                ki = kts[li].view(ntot, HKV, D)
                                vi = vts[li].view(ntot, HKV, D)
                                o2_f = o2_buf.view(ntot, HQ, D)
                                l2_f = lse2_buf.view(ntot, HQ)
                                ft_mod._fasttree_decode_stage1(qi, ki, vi, *aux[:6], SCALE, mid_o, mid_lse, aux[11], aux[12], HQ, D, HKV, mo.q_tiles, mo.kv_tiles)
                                ft_red[(ntot, HQ)](*aux[6:9], mid_o, mid_lse, o2_f, l2_f, l2_f.stride(0), mid_o.stride(0), mid_o.stride(1), mid_lse.stride(0), o2_f.stride(0), o2_f.stride(1), D, 4)
                                _fused_merge(o1_buf, lse1_buf, o2_buf, lse2_buf, out_buf)
                    elif bk == "binflash_split_gqa":
                        def prep():
                            return _prep_binflash(parents_2d, device)
                        m = prep()
                        def run_l(mm):
                            metas = mm["metas"]
                            pad = mm["padded"]
                            for li in range(L_ATTN):
                                prefix_lse_v3(qs[li], kps[li], vps[li], o1_buf, lse1_buf, SCALE, bq=16, bk=64, pref_lens=pl_t)
                                for b in range(B):
                                    mask_b, mp_b, ci_b, nf_b, nt_b, bm_b, bn_b, pk_b = metas[b]
                                    bf_pq[0, :, :N, :].copy_(qs[li][b].transpose(0, 1))
                                    bf_pk[0, :, :N, :].copy_(kts[li][b].transpose(0, 1))
                                    bf_pv[0, :, :N, :].copy_(vts[li][b].transpose(0, 1))
                                    bf_kern[(triton.cdiv(N, bm_b), HQ)](
                                        bf_pq, bf_pk, bf_pv, SCALE, bf_o, mask_b, mp_b, ci_b, nf_b, nt_b, bf_lse, 0.0,
                                        *bf_pq.stride(), bf_pk.stride(2), bf_pk.stride(3), bf_pv.stride(2), bf_pv.stride(3),
                                        bf_o.stride(2), bf_o.stride(3), *mask_b.stride(), *mp_b.stride(), ci_b.stride(0),
                                        HQ, HQ // HKV, pad, HQ,
                                        HEAD_DIM=D, BLOCK_M=bm_b, BLOCK_N=bn_b, USE_PACKED=pk_b,
                                        PRECISE=True, APPROX_SOFTMAX=False, num_warps=4, num_stages=1,
                                    )
                                    o2_buf[b].copy_(bf_o[0, :, :N, :].transpose(0, 1))
                                    lse2_buf[b].copy_(bf_lse[0, :, :N].transpose(0, 1))
                                _fused_merge(o1_buf, lse1_buf, o2_buf, lse2_buf, out_buf)
                    else:
                        raise ValueError(bk)

                    hw_reps = 10 if bk == "fasttree_split" else 15
                    if bk == "ours_gw_fused_v3":
                        prep_ev = 0.0
                        prep_hw = 0.0
                    elif bk in GPU_PREP_BACKENDS:
                        prep_ev = _time_event_blocks(prep, warmup=3, n_blocks=5, min_reps=15, max_reps=100, target_ms=3.0)
                        prep_hw = _time_host_wall(prep, warmup=3, reps=hw_reps)
                    else:
                        prep_ev = None
                        prep_hw = _time_host_wall(prep, warmup=2, reps=hw_reps)

                    exec_ev = _time_event_blocks(lambda: run_l(m), warmup=3, n_blocks=5, min_reps=2, max_reps=40, target_ms=10.0)
                    exec_hw = _time_host_wall(lambda: run_l(m), warmup=2, reps=hw_reps)

                    if bk in GPU_PREP_BACKENDS:
                        tot_ev = _time_event_blocks(lambda: run_l(prep()), warmup=3, n_blocks=5, min_reps=2, max_reps=40, target_ms=10.0)
                    else:
                        tot_ev = None
                    tot_hw = _time_host_wall(lambda: run_l(prep()), warmup=2, reps=hw_reps)

                    row_res[bk] = {
                        "prep_event_us": round(prep_ev, 2) if prep_ev is not None else None,
                        "prep_host_us": round(prep_hw, 2),
                        "exec_36l_event_us": round(exec_ev, 2),
                        "exec_36l_host_us": round(exec_hw, 2),
                        "total_36l_event_us": round(tot_ev, 2) if tot_ev is not None else None,
                        "total_36l_host_us": round(tot_hw, 2),
                    }
                append_jsonl(jl, {
                    "session_id": session_id, "label": lbl, "B": B, "N": N, "real_ns": real_ns,
                    "order": order,
                    "diag_fm_parents_only_us": {
                        "fm2_parents_event_us": round(fm2_par_ev, 2),
                        "fm2_parents_host_us": round(fm2_par_hw, 2),
                        "fm1_parents_event_us": round(fm1_par_ev, 2),
                        "fm1_parents_host_us": round(fm1_par_hw, 2),
                    },
                    "results": row_res,
                })
                print(
                    f"  [attn s{session_id} {lbl:11s}] "
                    f"Bit={row_res['ours_orig_qattn_fused_v3']['total_36l_host_us']:.0f} "
                    f"GW={row_res['ours_gw_fused_v3']['total_36l_host_us']:.0f} "
                    f"DFS={row_res['ours_dfs_fused_v3']['total_36l_host_us']:.0f} "
                    f"FMnG={row_res['flashmask_fa2_native_gpu_prep']['total_36l_host_us']:.0f} "
                    f"FMnC={row_res['flashmask_fa2_native_cpu_prep']['total_36l_host_us']:.0f} "
                    f"FMsG={row_res['flashmask_fa2_split_gpu_prep']['total_36l_host_us']:.0f} "
                    f"FT={row_res['fasttree_split']['total_36l_host_us']:.0f} "
                    f"Span={row_res['rel_spancast_cuda_mask']['total_36l_host_us']:.0f} "
                    f"SDPA={row_res['rel_sdpa_cuda_mask']['total_36l_host_us']:.0f}",
                    flush=True,
                )


def mode_verify_session(session_id: int) -> None:
    import flashinfer
    from transformers import AutoModelForCausalLM

    cap = json.loads(REPLAY_PATH.read_text())["steps"]
    sel_steps = [cap[i] for i in range(0, len(cap), 3)]
    assert len(sel_steps) == 30
    jl = DATA_DIR / f"_r4_verify_s{session_id}.jsonl"
    if jl.exists():
        jl.unlink()

    device = torch.device("cuda")
    dtype = torch.bfloat16
    repo = "HuggingFaceTB/SmolLM3-3B"
    hf_model = AutoModelForCausalLM.from_pretrained(repo, dtype=dtype, device_map="cuda").eval()
    for p in hf_model.parameters():
        p.requires_grad_(False)
    cfg = hf_model.config
    L = cfg.num_hidden_layers
    hq, hkv = cfg.num_attention_heads, cfg.num_key_value_heads
    d = getattr(cfg, "head_dim", None) or (cfg.hidden_size // hq)
    scale = 1.0 / math.sqrt(d)
    eps = cfg.rms_norm_eps
    bs = 16
    max_seq = 512
    max_bpr = math.ceil(max_seq / bs)

    k_cont = [torch.empty((1, hkv, max_seq, d), device=device, dtype=dtype) for _ in range(L)]
    v_cont = [torch.empty((1, hkv, max_seq, d), device=device, dtype=dtype) for _ in range(L)]
    k_nhd = [torch.empty((1, max_seq, hkv, d), device=device, dtype=dtype) for _ in range(L)]
    v_nhd = [torch.empty((1, max_seq, hkv, d), device=device, dtype=dtype) for _ in range(L)]
    kv_paged = [torch.zeros((max_bpr, hkv, bs, 2 * d), device=device, dtype=dtype) for _ in range(L)]
    bt = torch.arange(max_bpr, device=device, dtype=torch.int32).view(1, max_bpr).contiguous()
    ws = MetaWorkspace(device)

    ft_mod = ft_release()
    ft_red = ft_lse_reducer()
    bf_kern = bf_deriv()

    q_buf = torch.empty((1, 128, hq, d), device=device, dtype=dtype)
    kt_buf = torch.empty((1, 128, hkv, d), device=device, dtype=dtype)
    vt_buf = torch.empty((1, 128, hkv, d), device=device, dtype=dtype)
    o_buf = torch.empty((1, 128, hq, d), device=device, dtype=dtype)
    o1_buf = torch.empty((1, 128, hq, d), device=device, dtype=dtype)
    lse1_buf = torch.empty((1, 128, hq), device=device, dtype=torch.float32)
    o2_buf = torch.empty((1, 128, hq, d), device=device, dtype=dtype)
    lse2_buf = torch.empty((1, 128, hq), device=device, dtype=torch.float32)
    lse1_sc_buf = torch.empty((hq, 128), device=device, dtype=torch.float32)
    bf_pq = torch.zeros((1, hq, 128, d), device=device, dtype=dtype)
    bf_pk = torch.zeros((1, hkv, 128, d), device=device, dtype=dtype)
    bf_pv = torch.zeros((1, hkv, 128, d), device=device, dtype=dtype)
    bf_o = torch.empty_like(bf_pq)
    bf_lse = torch.empty((1, hq, 128), device=device, dtype=torch.float32)

    q_p_all = paddle.utils.dlpack.from_dlpack(q_buf)
    kt_p_all = paddle.utils.dlpack.from_dlpack(kt_buf)
    vt_p_all = paddle.utils.dlpack.from_dlpack(vt_buf)
    k_nhd_p = [paddle.utils.dlpack.from_dlpack(x) for x in k_nhd]
    v_nhd_p = [paddle.utils.dlpack.from_dlpack(x) for x in v_nhd]

    layers, embed, final_norm, lm_head = hf_model.model.layers, hf_model.model.embed_tokens, hf_model.model.norm, hf_model.lm_head

    @torch.no_grad()
    def prefill(pref_ids: list[int]) -> int:
        P = len(pref_ids)
        inp = torch.tensor(pref_ids, device=device, dtype=torch.long)
        pos = torch.arange(P, device=device, dtype=torch.long)
        cos, sin = hf_model.model.rotary_emb(torch.empty((1, P, cfg.hidden_size), device=device, dtype=dtype), pos.unsqueeze(0))
        cos, sin = cos.squeeze(0), sin.squeeze(0)
        h = embed(inp)
        blks = (pos // bs).long()
        inbs = (pos % bs).long()
        for li, lyr in enumerate(layers):
            u = F.rms_norm(h, (cfg.hidden_size,), lyr.input_layernorm.weight, eps)
            at = lyr.self_attn
            q = at.q_proj(u).view(P, hq, d)
            k = at.k_proj(u).view(P, hkv, d)
            v = at.v_proj(u).view(P, hkv, d)
            q, k = _apply_rope_ll(q, k, cos, sin)
            k_cont[li][0, :, :P, :].copy_(k.transpose(0, 1))
            v_cont[li][0, :, :P, :].copy_(v.transpose(0, 1))
            k_nhd[li][0, :P, :, :].copy_(k)
            v_nhd[li][0, :P, :, :].copy_(v)
            kv_paged[li][blks, :, inbs, :d] = k
            kv_paged[li][blks, :, inbs, d:] = v
            ao = flashinfer.single_prefill_with_kv_cache(q, k.transpose(0, 1), v.transpose(0, 1), kv_layout="HND", causal=True)
            h = h + at.o_proj(ao.view(P, hq * d))
            u2 = F.rms_norm(h, (cfg.hidden_size,), lyr.post_attention_layernorm.weight, eps)
            ml = lyr.mlp
            h = h + ml.down_proj(F.silu(ml.gate_proj(u2)) * ml.up_proj(u2))
        return P

    rng = np.random.default_rng(88001 + session_id * 101)
    s = paddle.device.Stream()
    with paddle.device.stream_guard(s):
        p_ptr = paddle.device.current_stream().__cuda_stream__()[1]
        with torch.cuda.stream(torch.cuda.ExternalStream(p_ptr, device=0)):
            # Pre-wrap FlashMask GPU workspace ONCE at model init on the active shared stream!
            fm_ws = FlashMaskMetaWorkspace(1, max_seq, 128, device=device)

            def prep_meta(bk: str, staged: dict[str, Any]) -> dict[str, Any]:
                pa = staged["pa"]
                P = staged["P"]
                n = staged["n"]
                par_t = staged["par_t"]
                dep_t = staged["dep_t"]
                m: dict[str, Any] = {"pl_t": staged["pl_t"], "cu_t": staged["cu_t"], "dep_t": dep_t}
                if bk == "ours_orig_qattn_fused_v3":
                    m["keys"], m["bits"], m["lens"], _ = build_orig_qattn_meta_dfs_cuda(par_t, dep_t, bq=16, gh=4, cap=128, ws=ws)
                elif bk == "ours_gw_fused_v3":
                    m["par_t"] = par_t
                elif bk == "ours_dfs_fused_v3":
                    m["anc"] = build_anc_table_cuda(par_t, dep_t, bq=16, max_anc=128, ws=ws)
                elif bk == "rel_sdpa_cuda_mask":
                    m["sdpa_m"] = build_sdpa_mask_cuda(par_t, P, ws=ws)
                elif bk == "rel_spancast_cuda_mask":
                    m["sc_m"] = build_spancast_bitmask_cuda(par_t, ws=ws).view(n, -1)
                elif bk == "flashmask_fa2_native_gpu_prep":
                    m["fm_t"], m["fm_p"] = build_flashmask_2ch_cuda(dep_t, P, ws=fm_ws)
                elif bk == "flashmask_fa2_native_cpu_prep":
                    m["fm_t"], m["fm_p"] = _build_fm_2ch_cpu([pa], P, device)
                elif bk == "flashmask_fa2_split_gpu_prep":
                    m["fm_t"], m["fm_p"] = build_flashmask_1ch_cuda(dep_t, ws=fm_ws)
                elif bk == "flashmask_fa2_split_cpu_prep":
                    m["fm_t"], m["fm_p"] = _build_fm_1ch_cpu([pa], device)
                elif bk == "fasttree_split":
                    m["ft"] = _prep_fasttree([pa])
                elif bk == "binflash_split_gqa":
                    m["bf"] = _prep_binflash([pa], device)
                else:
                    raise ValueError(bk)
                return m

            @torch.no_grad()
            def verify(bk: str, staged: dict[str, Any], meta: dict[str, Any], *, time_attn: bool = False, return_logits: bool = False):
                n = staged["n"]
                P = staged["P"]
                inp = staged["inp"]
                cos, sin = staged["cos"], staged["sin"]
                blks_w, inbs_w = staged["blks_w"], staged["inbs_w"]
                ao_b = o_buf[0, :n]
                attn_ms = 0.0
                e0 = torch.cuda.Event(enable_timing=True) if time_attn else None
                e1 = torch.cuda.Event(enable_timing=True) if time_attn else None
                h = embed(inp)
                for li, lyr in enumerate(layers):
                    u = F.rms_norm(h, (cfg.hidden_size,), lyr.input_layernorm.weight, eps)
                    at = lyr.self_attn
                    q = at.q_proj(u).view(n, hq, d)
                    k = at.k_proj(u).view(n, hkv, d)
                    v = at.v_proj(u).view(n, hkv, d)
                    q, k = _apply_rope_ll(q, k, cos, sin)
                    if time_attn:
                        e0.record()
                    if bk == "ours_orig_qattn_fused_v3":
                        orig_qattn_v3(q.contiguous().unsqueeze(0), k_cont[li][:, :, :P], v_cont[li][:, :, :P], k.contiguous().unsqueeze(0), v.contiguous().unsqueeze(0), meta["keys"], meta["bits"], meta["lens"], o_buf[:, :n], scale, fused_prefix=True, gh=4, pref_lens=meta["pl_t"])
                        ao = ao_b
                    elif bk == "ours_gw_fused_v3":
                        grouped_walk_v3(q.contiguous().unsqueeze(0), k_cont[li][:, :, :P], v_cont[li][:, :, :P], k.contiguous().unsqueeze(0), v.contiguous().unsqueeze(0), meta["par_t"], o_buf[:, :n], scale, fused_prefix=True, max_depth=128, pref_lens=meta["pl_t"])
                        ao = ao_b
                    elif bk == "ours_dfs_fused_v3":
                        dfs_compact_v3(q.contiguous().unsqueeze(0), k_cont[li][:, :, :P], v_cont[li][:, :, :P], k.contiguous().unsqueeze(0), v.contiguous().unsqueeze(0), meta["dep_t"], meta["anc"], o_buf[:, :n], scale, fused_prefix=True, gh=4, pref_lens=meta["pl_t"])
                        ao = ao_b
                    elif bk == "rel_sdpa_cuda_mask":
                        k_cont[li][0, :, P : P + n].copy_(k.transpose(0, 1))
                        v_cont[li][0, :, P : P + n].copy_(v.transpose(0, 1))
                        ao = F.scaled_dot_product_attention(q.transpose(0, 1).unsqueeze(0), k_cont[li][:, :, : P + n], v_cont[li][:, :, : P + n], attn_mask=meta["sdpa_m"], enable_gqa=True).squeeze(0).transpose(0, 1)
                    elif bk == "rel_spancast_cuda_mask":
                        q4 = q.contiguous().unsqueeze(0)
                        prefix_lse_v3(q4, k_cont[li][:, :, :P], v_cont[li][:, :, :P], o1_buf[:, :n], lse1_buf[:, :n], scale, bq=16, bk=64, pref_lens=meta["pl_t"])
                        kv_paged[li][blks_w, :, inbs_w, :d] = k
                        kv_paged[li][blks_w, :, inbs_w, d:] = v
                        lse1_sc_buf[:, :n].copy_(lse1_buf[0, :n].transpose(0, 1))
                        spancast_dense_tree_part(q4[0], kv_paged[li], bt, meta["sc_m"], meta["cu_t"], meta["pl_t"], ao_b, scale, n, o1=o1_buf[0, :n], lse1=lse1_sc_buf[:, :n], bq=16, bk=32, max_gs=4)
                        ao = ao_b
                    elif bk in ("flashmask_fa2_native_gpu_prep", "flashmask_fa2_native_cpu_prep"):
                        q_buf[0, :n].copy_(q)
                        k_nhd[li][0, P : P + n].copy_(k)
                        v_nhd[li][0, P : P + n].copy_(v)
                        op = paddle.nn.functional.flashmask_attention(
                            q_p_all[:, :n], k_nhd_p[li][:, : P + n], v_nhd_p[li][:, : P + n],
                            meta["fm_p"], causal=False, dropout=0.0, return_softmax_lse=False, training=False,
                        )
                        ao = torch.utils.dlpack.from_dlpack(op)[0]
                    elif bk in ("flashmask_fa2_split_gpu_prep", "flashmask_fa2_split_cpu_prep"):
                        q_buf[0, :n].copy_(q)
                        kt_buf[0, :n].copy_(k)
                        vt_buf[0, :n].copy_(v)
                        prefix_lse_v3(q_buf[:, :n], k_cont[li][:, :, :P], v_cont[li][:, :, :P], o1_buf[:, :n], lse1_buf[:, :n], scale, bq=16, bk=64, pref_lens=meta["pl_t"])
                        op, lp = paddle.nn.functional.flashmask_attention(
                            q_p_all[:, :n], kt_p_all[:, :n], vt_p_all[:, :n],
                            meta["fm_p"], causal=True, dropout=0.0, return_softmax_lse=True, training=False,
                        )
                        o2_t = torch.utils.dlpack.from_dlpack(op)
                        lse2_buf[:, :n].copy_(torch.utils.dlpack.from_dlpack(lp)[:, :, :n].transpose(1, 2))
                        _fused_merge(o1_buf[:, :n], lse1_buf[:, :n], o2_t, lse2_buf[:, :n], o_buf[:, :n])
                        ao = ao_b
                    elif bk == "fasttree_split":
                        q4 = q.contiguous().unsqueeze(0)
                        k4 = k.contiguous().unsqueeze(0)
                        v4 = v.contiguous().unsqueeze(0)
                        prefix_lse_v3(q4, k_cont[li][:, :, :P], v_cont[li][:, :, :P], o1_buf[:, :n], lse1_buf[:, :n], scale, bq=16, bk=64, pref_lens=meta["pl_t"])
                        mo = meta["ft"]["m"]
                        aux = mo.aux
                        mid_o, mid_lse = aux[9:11]
                        ft_mod._fasttree_decode_stage1(q4[0], k4[0], v4[0], *aux[:6], scale, mid_o, mid_lse, aux[11], aux[12], hq, d, hkv, mo.q_tiles, mo.kv_tiles)
                        ft_red[(n, hq)](*aux[6:9], mid_o, mid_lse, o2_buf[0, :n], lse2_buf[0, :n], lse2_buf[0, :n].stride(0), mid_o.stride(0), mid_o.stride(1), mid_lse.stride(0), o2_buf[0, :n].stride(0), o2_buf[0, :n].stride(1), d, 4)
                        _fused_merge(o1_buf[:, :n], lse1_buf[:, :n], o2_buf[:, :n], lse2_buf[:, :n], o_buf[:, :n])
                        ao = ao_b
                    elif bk == "binflash_split_gqa":
                        q4 = q.contiguous().unsqueeze(0)
                        prefix_lse_v3(q4, k_cont[li][:, :, :P], v_cont[li][:, :, :P], o1_buf[:, :n], lse1_buf[:, :n], scale, bq=16, bk=64, pref_lens=meta["pl_t"])
                        mask_b, mp_b, ci_b, nf_b, nt_b, bm_b, bn_b, pk_b = meta["bf"]["metas"][0]
                        pad = meta["bf"]["padded"]
                        bf_pq[0, :, :n, :].copy_(q4[0].transpose(0, 1))
                        bf_pk[0, :, :n, :].copy_(k.transpose(0, 1))
                        bf_pv[0, :, :n, :].copy_(v.transpose(0, 1))
                        bf_kern[(triton.cdiv(n, bm_b), hq)](
                            bf_pq, bf_pk, bf_pv, scale, bf_o, mask_b, mp_b, ci_b, nf_b, nt_b, bf_lse, 0.0,
                            *bf_pq.stride(), bf_pk.stride(2), bf_pk.stride(3), bf_pv.stride(2), bf_pv.stride(3),
                            bf_o.stride(2), bf_o.stride(3), *mask_b.stride(), *mp_b.stride(), ci_b.stride(0),
                            hq, hq // hkv, pad, hq,
                            HEAD_DIM=d, BLOCK_M=bm_b, BLOCK_N=bn_b, USE_PACKED=pk_b,
                            PRECISE=True, APPROX_SOFTMAX=False, num_warps=4, num_stages=1,
                        )
                        o2_buf[0, :n].copy_(bf_o[0, :, :n, :].transpose(0, 1))
                        lse2_buf[0, :n].copy_(bf_lse[0, :, :n].transpose(0, 1))
                        _fused_merge(o1_buf[:, :n], lse1_buf[:, :n], o2_buf[:, :n], lse2_buf[:, :n], o_buf[:, :n])
                        ao = ao_b
                    else:
                        raise ValueError(bk)
                    if time_attn:
                        e1.record()
                        torch.cuda.synchronize()
                        attn_ms += float(e0.elapsed_time(e1))
                    h = h + at.o_proj(ao.contiguous().view(n, hq * d))
                    u2 = F.rms_norm(h, (cfg.hidden_size,), lyr.post_attention_layernorm.weight, eps)
                    ml = lyr.mlp
                    h = h + ml.down_proj(F.silu(ml.gate_proj(u2)) * ml.up_proj(u2))
                logits = lm_head(F.rms_norm(h, (cfg.hidden_size,), final_norm.weight, eps))
                if return_logits:
                    return logits.argmax(dim=-1).tolist(), logits.float().clone(), attn_ms
                return logits.argmax(dim=-1).tolist(), attn_ms

            def stage_step(st: dict[str, Any], P: int) -> dict[str, Any]:
                pa = list(st["parents_dfs"])
                dp = list(st["depths_dfs"])
                n = len(pa)
                inp = torch.tensor(st["tree_tokens_dfs"], device=device, dtype=torch.long)
                pos = torch.tensor([P + x for x in dp], device=device, dtype=torch.long)
                cos, sin = hf_model.model.rotary_emb(torch.empty((1, n, cfg.hidden_size), device=device, dtype=dtype), pos.unsqueeze(0))
                tp = torch.arange(P, P + n, device=device)
                return {
                    "pa": pa, "dp": dp, "P": P, "n": n,
                    "par_t": torch.tensor([pa], device=device, dtype=torch.int32),
                    "dep_t": torch.tensor([dp], device=device, dtype=torch.int32),
                    "pl_t": torch.tensor([P], device=device, dtype=torch.int32),
                    "cu_t": torch.tensor([0, n], device=device, dtype=torch.int32),
                    "inp": inp, "cos": cos.squeeze(0), "sin": sin.squeeze(0),
                    "blks_w": (tp // bs).long(), "inbs_w": (tp % bs).long(),
                }

            # Warmup all 11 backends on step 0
            s0 = sel_steps[0]
            P0 = prefill(s0["prefix_tokens"])
            st0 = stage_step(s0, P0)
            for bk in ALL_BACKENDS:
                m0 = prep_meta(bk, st0)
                verify(bk, st0, m0)
            torch.cuda.synchronize()

            for idx_s, st in enumerate(sel_steps):
                P = prefill(st["prefix_tokens"])
                staged = stage_step(st, P)
                order = list(ALL_BACKENDS)
                rng.shuffle(order)

                ref_preds, ref_lg = None, None
                if session_id == 0:
                    rm = prep_meta("rel_sdpa_cuda_mask", staged)
                    ref_preds, ref_lg, _ = verify("rel_sdpa_cuda_mask", staged, rm, return_logits=True)

                e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                step_res = {}
                for bk in order:
                    # 1) Prep timing
                    if bk == "ours_gw_fused_v3":
                        p_ev_ms = 0.0
                        p_hw_ms = 0.0
                        meta = prep_meta(bk, staged)
                    else:
                        if bk in GPU_PREP_BACKENDS:
                            pe_vals = []
                            for _ in range(5):
                                e0.record()
                                for _ in range(10):
                                    meta = prep_meta(bk, staged)
                                e1.record()
                                torch.cuda.synchronize()
                                pe_vals.append(float(e0.elapsed_time(e1)) / 10.0)
                            p_ev_ms = float(np.median(pe_vals))
                        else:
                            p_ev_ms = None
                        ph_vals = []
                        for _ in range(4):
                            torch.cuda.synchronize()
                            t0 = time.perf_counter()
                            meta = prep_meta(bk, staged)
                            torch.cuda.synchronize()
                            ph_vals.append((time.perf_counter() - t0) * 1000.0)
                        p_hw_ms = float(np.median(ph_vals))

                    # 2) Prebuilt-metadata verify timing (event & host wall separately)
                    verify(bk, staged, meta)
                    ve_vals, vh_vals = [], []
                    for _ in range(4):
                        e0.record()
                        verify(bk, staged, meta)
                        e1.record()
                        torch.cuda.synchronize()
                        ve_vals.append(float(e0.elapsed_time(e1)))
                    for _ in range(3):
                        torch.cuda.synchronize()
                        t0 = time.perf_counter()
                        verify(bk, staged, meta)
                        torch.cuda.synchronize()
                        vh_vals.append((time.perf_counter() - t0) * 1000.0)

                    # 3) Direct single-bracket total step timing: verify(prep_meta())
                    if bk in GPU_PREP_BACKENDS:
                        te_vals = []
                        for _ in range(4):
                            e0.record()
                            verify(bk, staged, prep_meta(bk, staged))
                            e1.record()
                            torch.cuda.synchronize()
                            te_vals.append(float(e0.elapsed_time(e1)))
                        t_ev_ms = float(np.median(te_vals))
                    else:
                        t_ev_ms = None
                    th_vals = []
                    for _ in range(4):
                        torch.cuda.synchronize()
                        t0 = time.perf_counter()
                        verify(bk, staged, prep_meta(bk, staged))
                        torch.cuda.synchronize()
                        th_vals.append((time.perf_counter() - t0) * 1000.0)
                    t_hw_ms = float(np.median(th_vals))

                    # 4) Per-layer attention event sum & logits agreement
                    preds, lg, attn_ms = verify(bk, staged, meta, time_attn=True, return_logits=True)
                    agree_n = sum(1 for a, b in zip(preds, ref_preds) if a == b) if ref_preds is not None else -1
                    mad = float((lg - ref_lg).abs().max().item()) if ref_lg is not None else -1.0

                    step_res[bk] = {
                        "prep_event_ms": round(p_ev_ms, 4) if p_ev_ms is not None else None,
                        "prep_host_ms": round(p_hw_ms, 4),
                        "verify_event_ms": round(float(np.median(ve_vals)), 4),
                        "verify_host_ms": round(float(np.median(vh_vals)), 4),
                        "total_step_event_ms": round(t_ev_ms, 4) if t_ev_ms is not None else None,
                        "total_step_host_ms": round(t_hw_ms, 4),
                        "attn_36L_event_ms": round(attn_ms, 4),
                        "argmax_agree_count": agree_n,
                        "n_nodes": staged["n"],
                        "max_abs_logit_diff": round(mad, 5),
                    }
                append_jsonl(jl, {
                    "session_id": session_id, "step_idx_sel": idx_s,
                    "prompt_idx": st["prompt_idx"], "category": st["category"],
                    "P": P, "N": staged["n"], "results": step_res,
                })
            print(f"  [verify s{session_id}] DONE 30 steps x 11 backends", flush=True)
    del hf_model
    gc.collect()
    torch.cuda.empty_cache()


def _gmean_ratio(num: list[float] | np.ndarray, den: list[float] | np.ndarray) -> float:
    return float(np.exp(np.mean(np.log(np.asarray(num, dtype=np.float64) / np.asarray(den, dtype=np.float64)))))


def _twoway_cluster_gmean_ci(log_ratios: np.ndarray, n_boot: int = 10000, seed: int = 20260401) -> tuple[float, float, float]:
    """Two-way cluster bootstrap over [S, P] matrix of log(ref/cand)."""
    S, P = log_ratios.shape
    pt = float(np.exp(log_ratios.mean()))
    rng = np.random.default_rng(seed)
    idx_s = rng.integers(0, S, size=(n_boot, S))
    idx_p = rng.integers(0, P, size=(n_boot, P))
    # Vectorized chunked sampling to keep memory tiny
    boots = np.empty(n_boot, dtype=np.float64)
    chunk = 1000
    for start in range(0, n_boot, chunk):
        end = min(n_boot, start + chunk)
        cs = idx_s[start:end]  # [C, S]
        cp = idx_p[start:end]  # [C, P]
        # sub[c, i, j] = log_ratios[cs[c, i], cp[c, j]]
        sub = log_ratios[cs[:, :, None], cp[:, None, :]]
        boots[start:end] = np.exp(sub.mean(axis=(1, 2)))
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return round(pt, 4), round(float(lo), 4), round(float(hi), 4)


def mode_merge() -> None:
    proto = json.loads(PROTO_PATH.read_text())
    attn_rows = [json.loads(l) for s in range(5) for l in (DATA_DIR / f"_r4_attn_s{s}.jsonl").read_text().splitlines() if l.strip()]
    ver_rows = [json.loads(l) for s in range(5) for l in (DATA_DIR / f"_r4_verify_s{s}.jsonl").read_text().splitlines() if l.strip()]

    labels = list(dict.fromkeys(r["label"] for r in attn_rows))
    attn_summary: dict[str, Any] = {}
    for lbl in labels:
        sub = [r for r in attn_rows if r["label"] == lbl]
        B, N = sub[0]["B"], sub[0]["N"]
        real_ns = sub[0]["real_ns"]
        # Aggregate diagnostic parents-only FlashMask microbench across 5 sessions
        diag_d = {}
        for k in ["fm2_parents_event_us", "fm2_parents_host_us", "fm1_parents_event_us", "fm1_parents_host_us"]:
            diag_d[k + "_med"] = round(float(np.median([r["diag_fm_parents_only_us"][k] for r in sub])), 2)

        bks_d = {}
        for bk in ALL_BACKENDS:
            pe_raw = [next(r for r in sub if r["session_id"] == s)["results"][bk]["prep_event_us"] for s in range(5)]
            ph = [next(r for r in sub if r["session_id"] == s)["results"][bk]["prep_host_us"] for s in range(5)]
            ee = [next(r for r in sub if r["session_id"] == s)["results"][bk]["exec_36l_event_us"] for s in range(5)]
            eh = [next(r for r in sub if r["session_id"] == s)["results"][bk]["exec_36l_host_us"] for s in range(5)]
            te_raw = [next(r for r in sub if r["session_id"] == s)["results"][bk]["total_36l_event_us"] for s in range(5)]
            th = [next(r for r in sub if r["session_id"] == s)["results"][bk]["total_36l_host_us"] for s in range(5)]

            bit_th = [next(r for r in sub if r["session_id"] == s)["results"]["ours_orig_qattn_fused_v3"]["total_36l_host_us"] for s in range(5)]
            gw_th = [next(r for r in sub if r["session_id"] == s)["results"]["ours_gw_fused_v3"]["total_36l_host_us"] for s in range(5)]
            fmg_th = [next(r for r in sub if r["session_id"] == s)["results"]["flashmask_fa2_native_gpu_prep"]["total_36l_host_us"] for s in range(5)]
            sdpa_th = [next(r for r in sub if r["session_id"] == s)["results"]["rel_sdpa_cuda_mask"]["total_36l_host_us"] for s in range(5)]

            pe_med = round(float(np.median(pe_raw)), 2) if all(x is not None for x in pe_raw) else None
            ph_med = round(float(np.median(ph)), 2)
            ee_med = round(float(np.median(ee)), 2)
            eh_med = round(float(np.median(eh)), 2)
            te_med = round(float(np.median(te_raw)), 2) if all(x is not None for x in te_raw) else None
            th_med = round(float(np.median(th)), 2)

            bks_d[bk] = {
                "prep_event_us_med": pe_med,
                "prep_host_us_med": ph_med,
                "exec_36l_event_us_med": ee_med,
                "exec_36l_host_us_med": eh_med,
                "total_36l_event_us_med": te_med,
                "total_36l_host_us_med": th_med,
                "total_36l_host_5sess_minmax": [round(min(th), 2), round(max(th), 2)],
                "reconcile_exec_host_minus_event_us": round(eh_med - ee_med, 2),
                "reconcile_total_host_minus_sum_host_us": round(th_med - (ph_med + eh_med), 2),
                "reconcile_total_host_minus_prep_host_plus_exec_event_us": round(th_med - (ph_med + ee_med), 2),
                "reconcile_total_event_minus_sum_event_us": round(te_med - (pe_med + ee_med), 2) if (te_med is not None and pe_med is not None) else None,
                "reconcile_median_of_sum_host_us": round(float(np.median([a + b for a, b in zip(ph, eh)])), 2),
                "ratio_vs_bitmap_gmean": round(_gmean_ratio(th, bit_th), 4),
                "ratio_vs_gw_gmean": round(_gmean_ratio(th, gw_th), 4),
                "ratio_vs_fmn_gpu_gmean": round(_gmean_ratio(th, fmg_th), 4),
                "ratio_vs_fmn_gpu_5sess_minmax": [round(min(a / b for a, b in zip(th, fmg_th)), 4), round(max(a / b for a, b in zip(th, fmg_th)), 4)],
                "ratio_vs_sdpa_gmean": round(_gmean_ratio(th, sdpa_th), 4),
                "per_session_total_host_us": [round(x, 2) for x in th],
            }
        winner_tot = min(ALL_BACKENDS, key=lambda b: bks_d[b]["total_36l_host_us_med"])
        winner_exec = min(ALL_BACKENDS, key=lambda b: bks_d[b]["exec_36l_event_us_med"])
        winner_qattn = min(QATTN_MEMBERS, key=lambda b: bks_d[b]["total_36l_host_us_med"])
        fmn_gpu_beats = [b for b in QATTN_MEMBERS if bks_d["flashmask_fa2_native_gpu_prep"]["total_36l_host_us_med"] < bks_d[b]["total_36l_host_us_med"]]
        attn_summary[lbl] = {
            "B": B, "N": N, "real_ns": real_ns,
            "winner_total_36l_host": winner_tot,
            "winner_exec_36l_event": winner_exec,
            "winner_qattn_oracle_host": winner_qattn,
            "fmn_gpu_beats_qattn_members_host": fmn_gpu_beats,
            "diag_fm_parents_only_us": diag_d,
            "backends": bks_d,
        }

    # Fixed-implementation vs per-configuration QAttention oracle summary across all 12 configs
    fixed_vs_oracle: dict[str, Any] = {}
    for cand in QATTN_MEMBERS + ["qattn_family_oracle", "flashmask_fa2_native_gpu_prep", "flashmask_fa2_native_cpu_prep", "rel_spancast_cuda_mask", "rel_sdpa_cuda_mask"]:
        cand_tots = []
        fmg_tots = []
        fmc_tots = []
        sdpa_tots = []
        wins_overall = 0
        wins_vs_fmg = 0
        wins_5of5_vs_fmg = 0
        for lbl in labels:
            bks = attn_summary[lbl]["backends"]
            if cand == "qattn_family_oracle":
                wb = attn_summary[lbl]["winner_qattn_oracle_host"]
                c_s = bks[wb]["per_session_total_host_us"]
                c_med = bks[wb]["total_36l_host_us_med"]
            else:
                c_s = bks[cand]["per_session_total_host_us"]
                c_med = bks[cand]["total_36l_host_us_med"]
            fmg_s = bks["flashmask_fa2_native_gpu_prep"]["per_session_total_host_us"]
            fmg_med = bks["flashmask_fa2_native_gpu_prep"]["total_36l_host_us_med"]
            fmc_med = bks["flashmask_fa2_native_cpu_prep"]["total_36l_host_us_med"]
            sdpa_med = bks["rel_sdpa_cuda_mask"]["total_36l_host_us_med"]
            cand_tots.append(c_med)
            fmg_tots.append(fmg_med)
            fmc_tots.append(fmc_med)
            sdpa_tots.append(sdpa_med)
            if cand == "qattn_family_oracle":
                if attn_summary[lbl]["winner_total_36l_host"] in QATTN_MEMBERS:
                    wins_overall += 1
            elif attn_summary[lbl]["winner_total_36l_host"] == cand:
                wins_overall += 1
            if c_med < fmg_med:
                wins_vs_fmg += 1
            if sum(1 for a, b in zip(c_s, fmg_s) if a < b) == 5:
                wins_5of5_vs_fmg += 1
        # Speedup = comparator / cand (>1.0 means cand is faster)
        sp_fmg = [b / a for a, b in zip(cand_tots, fmg_tots)]
        sp_fmc = [b / a for a, b in zip(cand_tots, fmc_tots)]
        sp_sdpa = [b / a for a, b in zip(cand_tots, sdpa_tots)]
        fixed_vs_oracle[cand] = {
            "is_oracle_upper_bound": cand == "qattn_family_oracle",
            "overall_wins_of_12": wins_overall,
            "wins_vs_fmn_gpu_of_12": wins_vs_fmg,
            "wins_5of5_sessions_vs_fmn_gpu_of_12": wins_5of5_vs_fmg,
            "speedup_vs_fmn_gpu_gmean": round(float(np.exp(np.mean(np.log(sp_fmg)))), 4),
            "speedup_vs_fmn_gpu_minmax": [round(min(sp_fmg), 4), round(max(sp_fmg), 4)],
            "speedup_vs_fmn_cpu_gmean": round(float(np.exp(np.mean(np.log(sp_fmc)))), 4),
            "speedup_vs_fmn_cpu_minmax": [round(min(sp_fmc), 4), round(max(sp_fmc), 4)],
            "speedup_vs_sdpa_gmean": round(float(np.exp(np.mean(np.log(sp_sdpa)))), 4),
            "speedup_vs_sdpa_minmax": [round(min(sp_sdpa), 4), round(max(sp_sdpa), 4)],
        }

    # SmolLM3-3B full-model verification: 5 sessions x 30 prompts two-way cluster CIs
    ver_mat: dict[str, dict[str, np.ndarray]] = {}
    for bk in ALL_BACKENDS:
        ver_mat[bk] = {}
        for mkey in ["prep_host_ms", "verify_event_ms", "verify_host_ms", "total_step_host_ms", "attn_36L_event_ms"]:
            mat = np.empty((5, 30), dtype=np.float64)
            for s in range(5):
                ss = sorted([r for r in ver_rows if r["session_id"] == s], key=lambda x: x["step_idx_sel"])
                for i, r in enumerate(ss):
                    mat[s, i] = float(r["results"][bk][mkey])
            ver_mat[bk][mkey] = mat
        # Nullable event prep/total
        for mkey in ["prep_event_ms", "total_step_event_ms"]:
            if bk in GPU_PREP_BACKENDS:
                mat = np.empty((5, 30), dtype=np.float64)
                for s in range(5):
                    ss = sorted([r for r in ver_rows if r["session_id"] == s], key=lambda x: x["step_idx_sel"])
                    for i, r in enumerate(ss):
                        mat[s, i] = float(r["results"][bk][mkey])
                ver_mat[bk][mkey] = mat

    ver_summary: dict[str, Any] = {}
    for bk in ALL_BACKENDS:
        def s_means(k: str) -> list[float]:
            return [round(float(ver_mat[bk][k][s].mean()), 4) for s in range(5)]

        tot_m = ver_mat[bk]["total_step_host_ms"]
        vev_m = ver_mat[bk]["verify_event_ms"]
        vhw_m = ver_mat[bk]["verify_host_ms"]
        phw_m = ver_mat[bk]["prep_host_ms"]
        att_m = ver_mat[bk]["attn_36L_event_ms"]

        # Two-way cluster CIs: speedup of reference OVER bk (so ref / bk > 1 => bk faster)
        # Wait: keep convention clear! Report ref_bk / cand_bitmap (i.e. >1.0 means Bitmap is faster)
        # AND cand_bk / flashmask_gpu (>1.0 means FM-Nat-GPU is faster).
        lr_tot_vs_bit = np.log(tot_m / ver_mat["ours_orig_qattn_fused_v3"]["total_step_host_ms"])
        lr_tot_vs_fmg = np.log(tot_m / ver_mat["flashmask_fa2_native_gpu_prep"]["total_step_host_ms"])
        lr_tot_sdpa_over_bk = np.log(ver_mat["rel_sdpa_cuda_mask"]["total_step_host_ms"] / tot_m)
        lr_att_vs_bit = np.log(att_m / ver_mat["ours_orig_qattn_fused_v3"]["attn_36L_event_ms"])
        lr_ver_vs_bit = np.log(vev_m / ver_mat["ours_orig_qattn_fused_v3"]["verify_event_ms"])

        s0 = [r for r in ver_rows if r["session_id"] == 0]
        tot_nodes = sum(r["results"][bk]["n_nodes"] for r in s0)
        tot_agree = sum(r["results"][bk]["argmax_agree_count"] for r in s0)
        mads = [r["results"][bk]["max_abs_logit_diff"] for r in s0]

        tot_bit_pt, tot_bit_lo, tot_bit_hi = _twoway_cluster_gmean_ci(lr_tot_vs_bit, seed=20260401)
        tot_fmg_pt, tot_fmg_lo, tot_fmg_hi = _twoway_cluster_gmean_ci(lr_tot_vs_fmg, seed=20260402)
        sp_sdpa_pt, sp_sdpa_lo, sp_sdpa_hi = _twoway_cluster_gmean_ci(lr_tot_sdpa_over_bk, seed=20260403)
        att_bit_pt, att_bit_lo, att_bit_hi = _twoway_cluster_gmean_ci(lr_att_vs_bit, seed=20260404)
        ver_bit_pt, ver_bit_lo, ver_bit_hi = _twoway_cluster_gmean_ci(lr_ver_vs_bit, seed=20260405)

        sm_tot = s_means("total_step_host_ms")
        ver_summary[bk] = {
            "prep_event_ms_mean": round(float(ver_mat[bk]["prep_event_ms"].mean()), 4) if "prep_event_ms" in ver_mat[bk] else None,
            "prep_host_ms_mean": round(float(phw_m.mean()), 4),
            "verify_event_ms_mean": round(float(vev_m.mean()), 4),
            "verify_host_ms_mean": round(float(vhw_m.mean()), 4),
            "total_step_event_ms_mean": round(float(ver_mat[bk]["total_step_event_ms"].mean()), 4) if "total_step_event_ms" in ver_mat[bk] else None,
            "total_step_host_ms_mean": round(float(tot_m.mean()), 4),
            "total_step_host_5sess_means": sm_tot,
            "total_step_host_5sess_minmax": [min(sm_tot), max(sm_tot)],
            "attn_36L_event_ms_mean": round(float(att_m.mean()), 4),
            "ratio_bk_over_bitmap_total_twoway": {"gmean": tot_bit_pt, "ci95": [tot_bit_lo, tot_bit_hi]},
            "ratio_bk_over_fmn_gpu_total_twoway": {"gmean": tot_fmg_pt, "ci95": [tot_fmg_lo, tot_fmg_hi]},
            "speedup_sdpa_over_bk_total_twoway": {"gmean": sp_sdpa_pt, "ci95": [sp_sdpa_lo, sp_sdpa_hi]},
            "ratio_bk_over_bitmap_verify_event_twoway": {"gmean": ver_bit_pt, "ci95": [ver_bit_lo, ver_bit_hi]},
            "ratio_bk_over_bitmap_attn_event_twoway": {"gmean": att_bit_pt, "ci95": [att_bit_lo, att_bit_hi]},
            "reconcile_verify_host_minus_event_ms": round(float((vhw_m - vev_m).mean()), 4),
            "reconcile_total_host_minus_sum_host_ms": round(float((tot_m - (phw_m + vhw_m)).mean()), 4),
            "reconcile_total_host_minus_prep_host_plus_verify_event_ms": round(float((tot_m - (phw_m + vev_m)).mean()), 4),
            "argmax_agree_n": int(tot_agree),
            "argmax_total_nodes": int(tot_nodes),
            "argmax_agree_pct": round(100.0 * tot_agree / tot_nodes, 2),
            "max_logit_diff_med": round(float(np.median(mads)), 4),
            "max_logit_diff_max": round(float(max(mads)), 4),
        }

    out = {
        "provenance": provenance_dict(),
        "telemetry": capture_gpu_telemetry(),
        "protocol_id": proto["protocol_id"],
        "paddle_version": paddle.__version__,
        "paddle_fa_flag": paddle.get_flags(["FLAGS_flash_attn_version"]),
        "fasttree_config": FASTTREE_CFG,
        "binflash_tile": "auto",
        "n_sessions": 5,
        "bootstrap": {"method": "two-way cluster bootstrap (5 sessions x 30 prompts)", "n_resamples": 10000, "base_seed": 20260401},
        "attention_36l_p512": attn_summary,
        "fixed_vs_oracle_p512_12configs": fixed_vs_oracle,
        "smollm3_full_model_verification": ver_summary,
    }
    OUT_JSON.write_text(json.dumps(out, indent=2) + "\n")
    print(f"Saved merged R4 results -> {OUT_JSON}")
    print("\n=== ATTN 36L P=512 (total_36l_host_us_med) ===")
    for lbl, d in attn_summary.items():
        b = d["backends"]
        print(
            f"  {lbl:11s} B={d['B']} N={d['N']:3d} win={d['winner_total_36l_host']:30s} | "
            f"GW={b['ours_gw_fused_v3']['total_36l_host_us_med']:6.0f} "
            f"DFS={b['ours_dfs_fused_v3']['total_36l_host_us_med']:6.0f} "
            f"Bit={b['ours_orig_qattn_fused_v3']['total_36l_host_us_med']:6.0f} "
            f"FMnG={b['flashmask_fa2_native_gpu_prep']['total_36l_host_us_med']:6.0f} "
            f"FMnC={b['flashmask_fa2_native_cpu_prep']['total_36l_host_us_med']:6.0f} "
            f"FMsG={b['flashmask_fa2_split_gpu_prep']['total_36l_host_us_med']:6.0f} "
            f"FT={b['fasttree_split']['total_36l_host_us_med']:6.0f} "
            f"SDPA={b['rel_sdpa_cuda_mask']['total_36l_host_us_med']:6.0f}"
        )
    print("\n=== FIXED vs ORACLE (12 configs) ===")
    for k, v in fixed_vs_oracle.items():
        print(f"  {k:30s} ov_win={v['overall_wins_of_12']:2d}/12 vsFMnG={v['wins_vs_fmn_gpu_of_12']:2d}/12 (5/5:{v['wins_5of5_sessions_vs_fmn_gpu_of_12']:2d}) gm={v['speedup_vs_fmn_gpu_gmean']:.4f}x {v['speedup_vs_fmn_gpu_minmax']} vsSDPA={v['speedup_vs_sdpa_gmean']:.2f}x")
    print("\n=== SMOLLM3-3B FULL VERIFY (30 steps x 5 sessions) ===")
    for bk, v in ver_summary.items():
        print(
            f"  {bk:30s}: tot_hw={v['total_step_host_ms_mean']:6.3f}ms {v['total_step_host_5sess_minmax']} "
            f"prep_hw={v['prep_host_ms_mean']:.3f} ver_ev={v['verify_event_ms_mean']:.3f} attn_ev={v['attn_36L_event_ms_mean']:.3f} "
            f"bk/Bit={v['ratio_bk_over_bitmap_total_twoway']['gmean']:.4f} {v['ratio_bk_over_bitmap_total_twoway']['ci95']} "
            f"agree={v['argmax_agree_pct']:.2f}%"
        )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["attn-session", "verify-session", "merge"], required=True)
    ap.add_argument("--session-id", type=int, default=0)
    args = ap.parse_args()
    if args.mode == "attn-session":
        mode_attn_session(args.session_id)
    elif args.mode == "verify-session":
        mode_verify_session(args.session_id)
    else:
        mode_merge()


if __name__ == "__main__":
    main()
