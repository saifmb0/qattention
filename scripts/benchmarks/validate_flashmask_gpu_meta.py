"""Exhaustive validation of GPU-resident CUDA FlashMask index builders (1ch & 2ch, depths & parents-only).

Verifies:
  1. Bit-for-bit index equality vs. CPU `dfs_order` reference across:
       - All 180 trees in `results/final_confirmation/independent_spec_trees.jsonl` (P=0, 64, 512)
       - All 30 SmolLM3-3B verification steps in `.cache/artifacts/final_confirmation/smollm3_fixed_steps.json`
       - All 3 heterogeneous B=4 batches from the protocol
       - Boundary shapes: N=1/P=0, N=1/P=1, N=1/P=512, N=2/P=0, depth-255 chain (256 nodes),
         broad star (256 nodes), non-power-of-two (N=37/P=53, N=193/P=509), deep binary (N=511/P=128),
         large trees (N=2048/P=512, N=4096/P=1024), heterogeneous B=4 mixed chain+star+singleton+binary
  2. Consecutive workspace overwrite/reuse without re-wrapping DLPack (checks zero stale-buffer leakage).
  3. Paddle `flashmask_attention` acceptance of sliced `fm2_p[:, :, :P+n, :]` and `fm1_p[:, :, :n, :]`
     plus attention output accuracy vs. independent FP64 dense reference (BF16 and FP16) AND exact
     bit-for-bit equality (max_abs == 0.0) between GPU-prepared and CPU-prepared FlashMask FA2 outputs.
  4. Microbenchmark comparing `depths`-based vs. `parents`-only CUDA builders at B=1/4, N=32/96/192, P=512.
  5. Ordering constraint check: verifies FlashMask index mismatch under non-DFS (BFS) ordering.
"""
from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from src.pragmatic.env_utils import configure_safe_env

configure_safe_env()

import numpy as np
import paddle
import torch

from flashmask_meta_cuda import (
    FlashMaskMetaWorkspace,
    build_flashmask_1ch_cuda,
    build_flashmask_1ch_cuda_from_parents,
    build_flashmask_2ch_cuda,
    build_flashmask_2ch_cuda_from_parents,
    get_flashmask_meta_lib,
)
from src.journal_v2.kernels_v3 import prefix_lse_v3
from src.mlsys_tree_order import dfs_order
from src.ragged_attn import _fused_lse_merge_kernel

HQ, HKV, D = 16, 4, 128
SCALE = 1.0 / math.sqrt(D)
OUT_JSON = Path("paper/clustercomputing_r4/data/flashmask_gpu_validation.json")


def _depths_from_parents(parents_2d: list[list[int]]) -> list[list[int]]:
    out = []
    for par in parents_2d:
        dp = [0] * len(par)
        for i in range(1, len(par)):
            p = par[i]
            dp[i] = 0 if (p == i or p < 0) else (dp[p] + 1)
        out.append(dp)
    return out


def _cpu_fm_2ch(parents_2d: list[list[int]], P: int) -> np.ndarray:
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
    return arr


def _cpu_fm_1ch(parents_2d: list[list[int]]) -> np.ndarray:
    B = len(parents_2d)
    N = len(parents_2d[0])
    arr = np.empty((B, 1, N, 1), dtype=np.int32)
    for b in range(B):
        o = dfs_order(parents_2d[b])
        for k, end in enumerate(o.subtree_end):
            arr[b, 0, k, 0] = end
    return arr


def _fp64_dense_ref(q: torch.Tensor, kp: torch.Tensor, vp: torch.Tensor, kt: torch.Tensor, vt: torch.Tensor, parents_2d: list[list[int]]) -> torch.Tensor:
    B, N, hq, d = q.shape
    P = kp.shape[2]
    hkv = kp.shape[1]
    device = q.device
    qd, kpd, vpd, ktd, vtd = q.double(), kp.double(), vp.double(), kt.double(), vt.double()
    ref_o = torch.empty((B, N, hq, d), dtype=torch.float64, device=device)
    for b in range(B):
        par = parents_2d[b]
        m = torch.zeros((N, P + N), dtype=torch.bool, device=device)
        if P > 0:
            m[:, :P] = True
        for i in range(N):
            cur = i
            while True:
                m[i, P + cur] = True
                if cur == 0 or par[cur] == cur or par[cur] < 0:
                    break
                cur = par[cur]
        if P > 0:
            kf = torch.cat([kpd[b], ktd[b].transpose(0, 1)], dim=1)
            vf = torch.cat([vpd[b], vtd[b].transpose(0, 1)], dim=1)
        else:
            kf = ktd[b].transpose(0, 1)
            vf = vtd[b].transpose(0, 1)
        for h in range(hq):
            kv = h // (hq // hkv)
            sc = torch.matmul(qd[b, :, h, :], kf[kv].transpose(0, 1)) * (1.0 / math.sqrt(d))
            sc = sc.masked_fill(~m, float("-inf"))
            ref_o[b, :, h, :] = torch.matmul(torch.softmax(sc, dim=-1), vf[kv])
    return ref_o


def _fused_merge(o1: torch.Tensor, lse1: torch.Tensor, o2: torch.Tensor, lse2: torch.Tensor, out: torch.Tensor) -> None:
    n_pos = int(lse1.numel())
    _fused_lse_merge_kernel[(n_pos,)](lse1, lse2, o1, o2, out, n_pos, HEAD_DIM=D)


def _pad_het_parents(trees_list: list[dict[str, Any]]) -> list[list[int]]:
    max_n = max(int(t["actual_n"]) for t in trees_list)
    out = []
    for t in trees_list:
        p = list(t["parents_dfs"])
        while len(p) < max_n:
            p.append(0)
        out.append(p)
    return out


def _make_chain(n: int) -> list[int]:
    return [0 if i == 0 else i - 1 for i in range(n)]


def _make_star(n: int) -> list[int]:
    return [0 for _ in range(n)]


def _make_binary_dfs(n: int) -> list[int]:
    # Preorder DFS of complete binary tree of size n
    par = [0] * n
    stack = [(0, 0)]  # unused; build cleanly via heap->dfs
    order = []
    def dfs(u: int) -> None:
        if u >= n:
            return
        order.append(u)
        dfs(2 * u + 1)
        dfs(2 * u + 2)
    dfs(0)
    pos = {u: i for i, u in enumerate(order)}
    for i, u in enumerate(order):
        par[i] = 0 if u == 0 else pos[(u - 1) // 2]
    return par


def _make_random_dfs(n: int, seed: int) -> list[int]:
    rng = np.random.default_rng(seed)
    children = [[] for _ in range(n)]
    for i in range(1, n):
        p = int(rng.integers(0, i))
        children[p].append(i)
    order = []
    stack = [0]
    while stack:
        u = stack.pop()
        order.append(u)
        for c in reversed(children[u]):
            stack.append(c)
    raw_par = [0] * n
    for p, chs in enumerate(children):
        for c in chs:
            raw_par[c] = p
    pos = {u: i for i, u in enumerate(order)}
    return [0 if i == 0 else pos[raw_par[u]] for i, u in enumerate(order)]


def main() -> None:
    device = torch.device("cuda")
    get_flashmask_meta_lib()
    import flashmask_meta_cuda as fmc
    so_name = fmc._LIB_PATH.name if fmc._LIB_PATH else "unknown"
    print(f"Compiled CUDA FlashMask builder: {so_name}", flush=True)

    s = paddle.device.Stream()
    report: dict[str, Any] = {
        "shared_library": so_name,
        "index_validation": {},
        "attention_validation": {},
        "workspace_reuse_test": {},
        "non_dfs_constraint_check": {},
        "builder_microbench_us": {},
    }

    with paddle.device.stream_guard(s):
        p_ptr = paddle.device.current_stream().__cuda_stream__()[1]
        with torch.cuda.stream(torch.cuda.ExternalStream(p_ptr, device=0)):
            ws1 = FlashMaskMetaWorkspace(1, 5120, 4096, device=device)
            ws4 = FlashMaskMetaWorkspace(4, 1024, 512, device=device)

            # 1a. All 180 real speculative trees at P=0, 64, 512
            trees_list = [json.loads(l) for l in Path("results/final_confirmation/independent_spec_trees.jsonl").read_text().splitlines() if l.strip()]
            trees_by_id = {r["tree_id"]: r for r in trees_list}
            assert len(trees_list) == 180
            n_180_checks = 0
            for t in trees_list:
                pa = [list(t["parents_dfs"])]
                dp = _depths_from_parents(pa)
                par_t = torch.tensor(pa, device=device, dtype=torch.int32)
                dep_t = torch.tensor(dp, device=device, dtype=torch.int32)
                ref1 = torch.from_numpy(_cpu_fm_1ch(pa)).to(device)
                g1d, _ = build_flashmask_1ch_cuda(dep_t, ws=ws1)
                g1p, _ = build_flashmask_1ch_cuda_from_parents(par_t, ws=ws1)
                assert torch.equal(g1d, ref1) and torch.equal(g1p, ref1), f"1ch mismatch tree_id={t['tree_id']}"
                for P in (0, 64, 512):
                    ref2 = torch.from_numpy(_cpu_fm_2ch(pa, P)).to(device)
                    g2d, _ = build_flashmask_2ch_cuda(dep_t, P, ws=ws1)
                    g2p, _ = build_flashmask_2ch_cuda_from_parents(par_t, P, ws=ws1)
                    assert torch.equal(g2d, ref2) and torch.equal(g2p, ref2), f"2ch mismatch tree_id={t['tree_id']} P={P}"
                    n_180_checks += 1
            report["index_validation"]["spec_trees_180"] = {
                "n_trees": len(trees_list),
                "prefixes_checked": [0, 64, 512],
                "total_2ch_checks": n_180_checks,
                "total_1ch_checks": len(trees_list),
                "all_bit_exact_depths_and_parents": True,
            }
            print(f"[PASS] All 180 spec trees x P={{0,64,512}} bit-exact (depths & parents-only, 1ch & 2ch)", flush=True)

            # 1b. All 30 SmolLM3-3B captured steps
            cap = json.loads(Path(".cache/artifacts/final_confirmation/smollm3_fixed_steps.json").read_text())["steps"]
            sel_steps = [cap[i] for i in range(0, len(cap), 3)]
            assert len(sel_steps) == 30
            for idx, st in enumerate(sel_steps):
                pa = [list(st["parents_dfs"])]
                dp = [list(st["depths_dfs"])]
                P = len(st["prefix_tokens"])
                assert dp == _depths_from_parents(pa), f"step {idx} depths mismatch"
                par_t = torch.tensor(pa, device=device, dtype=torch.int32)
                dep_t = torch.tensor(dp, device=device, dtype=torch.int32)
                ref1 = torch.from_numpy(_cpu_fm_1ch(pa)).to(device)
                ref2 = torch.from_numpy(_cpu_fm_2ch(pa, P)).to(device)
                g1d, _ = build_flashmask_1ch_cuda(dep_t, ws=ws1)
                g1p, _ = build_flashmask_1ch_cuda_from_parents(par_t, ws=ws1)
                g2d, _ = build_flashmask_2ch_cuda(dep_t, P, ws=ws1)
                g2p, _ = build_flashmask_2ch_cuda_from_parents(par_t, P, ws=ws1)
                assert torch.equal(g1d, ref1) and torch.equal(g1p, ref1)
                assert torch.equal(g2d, ref2) and torch.equal(g2p, ref2)
            report["index_validation"]["smollm3_30_steps"] = {
                "n_steps": 30,
                "all_bit_exact_depths_and_parents": True,
            }
            print("[PASS] All 30 SmolLM3-3B verification steps bit-exact (depths & parents-only, 1ch & 2ch)", flush=True)

            # 1c. Heterogeneous B=4 batches + boundary shapes
            proto = json.loads(Path("paper/clustercomputing_r4/data/r4_flashmask_gpu_protocol.json").read_text())
            het_cases = []
            for lbl, tids in proto["smollm3_attention_benchmark"]["b4_heterogeneous_batches"].items():
                het_cases.append((lbl, _pad_het_parents([trees_by_id[tid] for tid in tids]), 512))
            # Mixed chain + star + singleton + random DFS padded to 256
            mixed_pars = [
                _make_chain(256),
                _make_star(256),
                [0] * 256,
                _make_random_dfs(256, seed=42),
            ]
            het_cases.append(("B4_mixed_chain_star_sing_rand", mixed_pars, 512))
            for lbl, pa, P in het_cases:
                dp = _depths_from_parents(pa)
                par_t = torch.tensor(pa, device=device, dtype=torch.int32)
                dep_t = torch.tensor(dp, device=device, dtype=torch.int32)
                ref1 = torch.from_numpy(_cpu_fm_1ch(pa)).to(device)
                ref2 = torch.from_numpy(_cpu_fm_2ch(pa, P)).to(device)
                g1d, _ = build_flashmask_1ch_cuda(dep_t, ws=ws4)
                g1p, _ = build_flashmask_1ch_cuda_from_parents(par_t, ws=ws4)
                g2d, _ = build_flashmask_2ch_cuda(dep_t, P, ws=ws4)
                g2p, _ = build_flashmask_2ch_cuda_from_parents(par_t, P, ws=ws4)
                assert torch.equal(g1d, ref1) and torch.equal(g1p, ref1), f"het 1ch fail {lbl}"
                assert torch.equal(g2d, ref2) and torch.equal(g2p, ref2), f"het 2ch fail {lbl}"
            report["index_validation"]["heterogeneous_b4"] = {
                "cases": [c[0] for c in het_cases],
                "all_bit_exact_depths_and_parents": True,
            }
            print("[PASS] All 4 heterogeneous B=4 batches bit-exact", flush=True)

            boundaries = [
                ("N1_P0", [[0]], 0),
                ("N1_P1", [[0]], 1),
                ("N1_P512", [[0]], 512),
                ("N2_P0_chain", [[0, 0]], 0),
                ("N37_P53_rand", [_make_random_dfs(37, 11)], 53),
                ("N193_P509_rand", [_make_random_dfs(193, 19)], 509),
                ("N256_P64_chain_d255", [_make_chain(256)], 64),
                ("N256_P64_star", [_make_star(256)], 64),
                ("N511_P128_binary", [_make_binary_dfs(511)], 128),
                ("N2048_P512_rand", [_make_random_dfs(2048, 77)], 512),
                ("N4096_P1024_rand", [_make_random_dfs(4096, 88)], 1024),
            ]
            for lbl, pa, P in boundaries:
                dp = _depths_from_parents(pa)
                par_t = torch.tensor(pa, device=device, dtype=torch.int32)
                dep_t = torch.tensor(dp, device=device, dtype=torch.int32)
                ref1 = torch.from_numpy(_cpu_fm_1ch(pa)).to(device)
                ref2 = torch.from_numpy(_cpu_fm_2ch(pa, P)).to(device)
                g1d, _ = build_flashmask_1ch_cuda(dep_t, ws=ws1)
                g1p, _ = build_flashmask_1ch_cuda_from_parents(par_t, ws=ws1)
                g2d, _ = build_flashmask_2ch_cuda(dep_t, P, ws=ws1)
                g2p, _ = build_flashmask_2ch_cuda_from_parents(par_t, P, ws=ws1)
                assert torch.equal(g1d, ref1) and torch.equal(g1p, ref1), f"boundary 1ch fail {lbl}"
                assert torch.equal(g2d, ref2) and torch.equal(g2p, ref2), f"boundary 2ch fail {lbl}"
            # Also test N > MAX_SMEM_N (4097) global fallback
            pa_big = [_make_random_dfs(4097, 99)]
            ws_big = FlashMaskMetaWorkspace(1, 4161, 4097, device=device)
            dp_big = _depths_from_parents(pa_big)
            ref1_big = torch.from_numpy(_cpu_fm_1ch(pa_big)).to(device)
            ref2_big = torch.from_numpy(_cpu_fm_2ch(pa_big, 64)).to(device)
            g1d, _ = build_flashmask_1ch_cuda(torch.tensor(dp_big, device=device, dtype=torch.int32), ws=ws_big)
            g1p, _ = build_flashmask_1ch_cuda_from_parents(torch.tensor(pa_big, device=device, dtype=torch.int32), ws=ws_big)
            g2d, _ = build_flashmask_2ch_cuda(torch.tensor(dp_big, device=device, dtype=torch.int32), 64, ws=ws_big)
            g2p, _ = build_flashmask_2ch_cuda_from_parents(torch.tensor(pa_big, device=device, dtype=torch.int32), 64, ws=ws_big)
            assert torch.equal(g1d, ref1_big) and torch.equal(g1p, ref1_big)
            assert torch.equal(g2d, ref2_big) and torch.equal(g2p, ref2_big)
            del ws_big
            report["index_validation"]["boundary_shapes"] = {
                "cases": [b[0] for b in boundaries] + ["N4097_P64_global_fallback"],
                "all_bit_exact_depths_and_parents": True,
            }
            print("[PASS] All 12 boundary shapes including depth-255 chain, star, non-pow2, N=4096, and N=4097 global fallback bit-exact", flush=True)

            # 2. Attention numerical verification vs FP64 dense AND bit-for-bit GPU-prep vs CPU-prep
            attn_cases = [
                ("B4_N192_het_P512_bf16", _pad_het_parents([trees_by_id[t] for t in [4, 9, 64, 124]]), 512, torch.bfloat16),
                ("B4_N192_het_P512_fp16", _pad_het_parents([trees_by_id[t] for t in [4, 9, 64, 124]]), 512, torch.float16),
                ("B4_mixed_P512_bf16", mixed_pars, 512, torch.bfloat16),
                ("B1_N37_P53_sliced_bf16", [_make_random_dfs(37, 11)], 53, torch.bfloat16),
                ("B1_N1_P1_sliced_bf16", [[0]], 1, torch.bfloat16),
                ("B1_N1_P512_sliced_bf16", [[0]], 512, torch.bfloat16),
                ("B1_N256_P64_chain_d255_bf16", [_make_chain(256)], 64, torch.bfloat16),
                ("B1_N256_P64_star_bf16", [_make_star(256)], 64, torch.bfloat16),
                ("B1_N96_P0_bf16", [list(trees_by_id[2]["parents_dfs"])], 0, torch.bfloat16),
            ]
            attn_results = {}
            for lbl, pa, P, dt in attn_cases:
                B, N = len(pa), len(pa[0])
                torch.manual_seed(1234 + N + P)
                q = torch.randn((B, N, HQ, D), device=device, dtype=dt)
                kp = torch.randn((B, HKV, max(P, 1), D), device=device, dtype=dt)[:, :, :P, :]
                vp = torch.randn((B, HKV, max(P, 1), D), device=device, dtype=dt)[:, :, :P, :]
                kt = torch.randn((B, N, HKV, D), device=device, dtype=dt)
                vt = torch.randn((B, N, HKV, D), device=device, dtype=dt)
                ref_o = _fp64_dense_ref(q, kp, vp, kt, vt, pa)

                kc = torch.cat([kp.transpose(1, 2), kt], dim=1).contiguous() if P > 0 else kt.contiguous()
                vc = torch.cat([vp.transpose(1, 2), vt], dim=1).contiguous() if P > 0 else vt.contiguous()
                q_p = paddle.utils.dlpack.from_dlpack(q)
                kc_p = paddle.utils.dlpack.from_dlpack(kc)
                vc_p = paddle.utils.dlpack.from_dlpack(vc)
                kt_p = paddle.utils.dlpack.from_dlpack(kt)
                vt_p = paddle.utils.dlpack.from_dlpack(vt)

                ws = ws1 if B == 1 else ws4
                dp = _depths_from_parents(pa)
                dep_t = torch.tensor(dp, device=device, dtype=torch.int32)

                # Native 2ch: GPU vs CPU
                _, mp2_gpu = build_flashmask_2ch_cuda(dep_t, P, ws=ws)
                mp2_cpu_t = torch.from_numpy(_cpu_fm_2ch(pa, P)).to(device)
                mp2_cpu = paddle.utils.dlpack.from_dlpack(mp2_cpu_t)
                op_nat_g = paddle.nn.functional.flashmask_attention(q_p, kc_p, vc_p, mp2_gpu, causal=False, dropout=0.0, return_softmax_lse=False, training=False)
                op_nat_c = paddle.nn.functional.flashmask_attention(q_p, kc_p, vc_p, mp2_cpu, causal=False, dropout=0.0, return_softmax_lse=False, training=False)
                on_g = torch.utils.dlpack.from_dlpack(op_nat_g)
                on_c = torch.utils.dlpack.from_dlpack(op_nat_c)
                diff_nat_gpu_cpu = float((on_g.float() - on_c.float()).abs().max().item())
                diff_nat = (on_g.double() - ref_o).abs()
                nat_rel = float(diff_nat.norm().item() / ref_o.norm().item())
                assert diff_nat_gpu_cpu == 0.0, f"{lbl} native GPU!=CPU: {diff_nat_gpu_cpu}"
                tol_max = 0.05 if dt == torch.bfloat16 else 0.01
                assert float(diff_nat.max().item()) < tol_max, f"{lbl} native max_abs={diff_nat.max().item()}"

                entry: dict[str, Any] = {
                    "dtype": str(dt).replace("torch.", ""),
                    "B": B, "P": P, "N": N,
                    "native_gpu_vs_cpu_max_abs": diff_nat_gpu_cpu,
                    "native_vs_fp64_max_abs": round(float(diff_nat.max().item()), 6),
                    "native_vs_fp64_mean_abs": round(float(diff_nat.mean().item()), 6),
                    "native_vs_fp64_rel_l2": round(nat_rel, 6),
                }

                # Split 1ch (when P > 0)
                if P > 0:
                    o1 = torch.empty_like(q)
                    lse1 = torch.empty((B, N, HQ), device=device, dtype=torch.float32)
                    pl_t = torch.full((B,), P, device=device, dtype=torch.int32)
                    prefix_lse_v3(q, kp, vp, o1, lse1, SCALE, bq=16, bk=64, pref_lens=pl_t)
                    _, mp1_gpu = build_flashmask_1ch_cuda(dep_t, ws=ws)
                    mp1_cpu_t = torch.from_numpy(_cpu_fm_1ch(pa)).to(device)
                    mp1_cpu = paddle.utils.dlpack.from_dlpack(mp1_cpu_t)
                    op_s_g, lp_s_g = paddle.nn.functional.flashmask_attention(q_p, kt_p, vt_p, mp1_gpu, causal=True, dropout=0.0, return_softmax_lse=True, training=False)
                    op_s_c, lp_s_c = paddle.nn.functional.flashmask_attention(q_p, kt_p, vt_p, mp1_cpu, causal=True, dropout=0.0, return_softmax_lse=True, training=False)
                    o2_g = torch.utils.dlpack.from_dlpack(op_s_g)
                    o2_c = torch.utils.dlpack.from_dlpack(op_s_c)
                    lse2_g = torch.utils.dlpack.from_dlpack(lp_s_g)[:, :, :N].transpose(1, 2).contiguous()
                    lse2_c = torch.utils.dlpack.from_dlpack(lp_s_c)[:, :, :N].transpose(1, 2).contiguous()
                    out_g = torch.empty_like(q)
                    out_c = torch.empty_like(q)
                    _fused_merge(o1, lse1, o2_g, lse2_g, out_g)
                    _fused_merge(o1, lse1, o2_c, lse2_c, out_c)
                    diff_sp_gpu_cpu = float((out_g.float() - out_c.float()).abs().max().item())
                    diff_sp = (out_g.double() - ref_o).abs()
                    sp_rel = float(diff_sp.norm().item() / ref_o.norm().item())
                    assert diff_sp_gpu_cpu == 0.0, f"{lbl} split GPU!=CPU: {diff_sp_gpu_cpu}"
                    assert float(diff_sp.max().item()) < tol_max, f"{lbl} split max_abs={diff_sp.max().item()}"
                    entry.update({
                        "split_gpu_vs_cpu_max_abs": diff_sp_gpu_cpu,
                        "split_vs_fp64_max_abs": round(float(diff_sp.max().item()), 6),
                        "split_vs_fp64_mean_abs": round(float(diff_sp.mean().item()), 6),
                        "split_vs_fp64_rel_l2": round(sp_rel, 6),
                    })
                attn_results[lbl] = entry
                print(f"[PASS] Attn {lbl}: nat_max={entry['native_vs_fp64_max_abs']:.5f} nat_g-c={diff_nat_gpu_cpu}", flush=True)
            report["attention_validation"] = attn_results

            # 3. Consecutive workspace overwrite/reuse test (no re-wrapping)
            stA, stB = sel_steps[0], sel_steps[15]
            pA, pB = len(stA["prefix_tokens"]), len(stB["prefix_tokens"])
            ws_reuse = FlashMaskMetaWorkspace(1, 512, 128, device=device)
            ptr_before = ws_reuse.fm2_t.data_ptr()
            # Run A (larger/smaller check) then overwrite with B then overwrite back with A
            outs = []
            for st, P in [(stA, pA), (stB, pB), (stA, pA)]:
                n = len(st["parents_dfs"])
                dep_t = torch.tensor([st["depths_dfs"]], device=device, dtype=torch.int32)
                torch.manual_seed(777)
                q = torch.randn((1, n, HQ, D), device=device, dtype=torch.bfloat16)
                kc = torch.randn((1, P + n, HKV, D), device=device, dtype=torch.bfloat16)
                vc = torch.randn((1, P + n, HKV, D), device=device, dtype=torch.bfloat16)
                _, mp2 = build_flashmask_2ch_cuda(dep_t, P, ws=ws_reuse)
                op = paddle.nn.functional.flashmask_attention(
                    paddle.utils.dlpack.from_dlpack(q),
                    paddle.utils.dlpack.from_dlpack(kc),
                    paddle.utils.dlpack.from_dlpack(vc),
                    mp2, causal=False, dropout=0.0, return_softmax_lse=False, training=False,
                )
                outs.append(torch.utils.dlpack.from_dlpack(op).clone())
                assert ws_reuse.fm2_t.data_ptr() == ptr_before
            # Check step B against independent CPU build
            ref_m = torch.from_numpy(_cpu_fm_2ch([stB["parents_dfs"]], pB)).to(device)
            nB = len(stB["parents_dfs"])
            torch.manual_seed(777)
            qB = torch.randn((1, nB, HQ, D), device=device, dtype=torch.bfloat16)
            kcB = torch.randn((1, pB + nB, HKV, D), device=device, dtype=torch.bfloat16)
            vcB = torch.randn((1, pB + nB, HKV, D), device=device, dtype=torch.bfloat16)
            opB_ref = paddle.nn.functional.flashmask_attention(
                paddle.utils.dlpack.from_dlpack(qB),
                paddle.utils.dlpack.from_dlpack(kcB),
                paddle.utils.dlpack.from_dlpack(vcB),
                paddle.utils.dlpack.from_dlpack(ref_m),
                causal=False, dropout=0.0, return_softmax_lse=False, training=False,
            )
            diff_A = float((outs[0].float() - outs[2].float()).abs().max().item())
            diff_B = float((outs[1].float() - torch.utils.dlpack.from_dlpack(opB_ref).float()).abs().max().item())
            assert diff_A == 0.0 and diff_B == 0.0
            report["workspace_reuse_test"] = {
                "ptr_unchanged": True,
                "stepA_first_vs_third_max_abs": diff_A,
                "stepB_reused_vs_fresh_cpu_max_abs": diff_B,
                "passed": True,
            }
            print("[PASS] Consecutive workspace overwrite/reuse (no re-wrap, zero stale state)", flush=True)

            # 4. Non-DFS (BFS) ordering constraint check
            # Root 0 -> children 1, 2; node 1 -> child 3. BFS parents=[0, 0, 0, 1] (non-DFS!)
            bfs_par = [0, 0, 0, 1]
            bfs_dep = [0, 1, 1, 2]
            # True visibility for node 3 is {0, 1, 3} (NOT {0, 1, 2, 3} or {0, 3}).
            # A DFS interval builder assumes contiguous subtrees, so end_1 stops at node 2 (dep 1 <= 1),
            # failing to include node 3 in node 1's subtree!
            g1_bfs, _ = build_flashmask_1ch_cuda(torch.tensor([bfs_dep], device=device, dtype=torch.int32), ws=ws1)
            end_1 = int(g1_bfs[0, 0, 1, 0].item())
            # Node 3 is NOT covered by interval [1, end_1) = [1, 2)
            report["non_dfs_constraint_check"] = {
                "bfs_parents": bfs_par,
                "bfs_depths": bfs_dep,
                "node1_subtree_end_from_dfs_builder": end_1,
                "descendant_node3_covered": bool(end_1 > 3),
                "note": "FlashMask's contiguous-interval representation requires DFS preorder; arbitrary/BFS permutations cannot be represented as a single [start, end) interval per key column.",
            }
            print(f"[INFO] Non-DFS BFS check: node1 end={end_1}, descendant node 3 covered={end_1 > 3}", flush=True)

            # 5. Microbenchmark: depths-based vs parents-only CUDA builders
            def time_ev_host(fn, reps: int = 50):
                for _ in range(10):
                    fn()
                torch.cuda.synchronize()
                e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                ev_b = []
                for _ in range(5):
                    e0.record()
                    for _ in range(reps):
                        fn()
                    e1.record()
                    torch.cuda.synchronize()
                    ev_b.append(float(e0.elapsed_time(e1)) * 1000.0 / reps)
                hw = []
                for _ in range(20):
                    torch.cuda.synchronize()
                    t0 = time.perf_counter()
                    fn()
                    torch.cuda.synchronize()
                    hw.append((time.perf_counter() - t0) * 1e6)
                return round(float(np.median(ev_b)), 2), round(float(np.median(hw)), 2)

            mb = {}
            for lbl, tids in [
                ("B1_N32", [0]), ("B1_N96", [2]), ("B1_N192", [4]),
                ("B4_N32_het", [0, 5, 60, 120]), ("B4_N96_het", [2, 7, 62, 122]), ("B4_N192_het", [4, 9, 64, 124]),
            ]:
                pa = _pad_het_parents([trees_by_id[t] for t in tids]) if len(tids) > 1 else [list(trees_by_id[tids[0]]["parents_dfs"])]
                B = len(pa)
                dp = _depths_from_parents(pa)
                par_t = torch.tensor(pa, device=device, dtype=torch.int32)
                dep_t = torch.tensor(dp, device=device, dtype=torch.int32)
                ws = ws1 if B == 1 else ws4
                ev2d, hw2d = time_ev_host(lambda: build_flashmask_2ch_cuda(dep_t, 512, ws=ws))
                ev2p, hw2p = time_ev_host(lambda: build_flashmask_2ch_cuda_from_parents(par_t, 512, ws=ws))
                ev1d, hw1d = time_ev_host(lambda: build_flashmask_1ch_cuda(dep_t, ws=ws))
                ev1p, hw1p = time_ev_host(lambda: build_flashmask_1ch_cuda_from_parents(par_t, ws=ws))
                # Also compare CPU NumPy builder
                hw2_cpu = []
                for _ in range(15):
                    t0 = time.perf_counter()
                    t = torch.from_numpy(_cpu_fm_2ch(pa, 512)).to(device)
                    _ = paddle.utils.dlpack.from_dlpack(t)
                    torch.cuda.synchronize()
                    hw2_cpu.append((time.perf_counter() - t0) * 1e6)
                mb[lbl] = {
                    "fm2_depths_event_us": ev2d, "fm2_depths_host_us": hw2d,
                    "fm2_parents_event_us": ev2p, "fm2_parents_host_us": hw2p,
                    "fm1_depths_event_us": ev1d, "fm1_depths_host_us": hw1d,
                    "fm1_parents_event_us": ev1p, "fm1_parents_host_us": hw1p,
                    "fm2_cpu_host_us": round(float(np.median(hw2_cpu)), 2),
                }
                print(f"  [micro {lbl:12s}] fm2_dep={ev2d:.2f}us(ev)/{hw2d:.2f}us(hw)  fm2_par={ev2p:.2f}us(ev)/{hw2p:.2f}us(hw)  cpu={mb[lbl]['fm2_cpu_host_us']:.1f}us", flush=True)
            report["builder_microbench_us"] = mb

    OUT_JSON.write_text(json.dumps(report, indent=2) + "\n")
    print(f"Wrote {OUT_JSON}", flush=True)


if __name__ == "__main__":
    main()
