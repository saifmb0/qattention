"""R8 Experiment B: CUDA Graph Launch-Overhead Isolation (Ada / H100 / B200).

Compares eager standalone 36-layer execution against CUDA Graph replay across:
  - Model: HuggingFaceTB/SmolLM3-3B (BF16, L=36, Hq=16, Hkv=4, D=128, Gh=4)
  - B = 1, preselected 6 representative R7 traces (2 code, 2 nlg, 2 math; N in [92, 96])
  - P in {64, 512, 1024}
  - Backends: Grouped Walk v3, DFS Compact v3, Bounded Bitmap Compaction v3
  - Execution modes (identical preallocated tensors, strides, topology, specialization):
      1. Eager prepared (36 layers)
      2. Eager prep-inclusive (GPU metadata builder + 36 layers)
      3. CUDA Graph prepared (captured 36 layers)
      4. CUDA Graph prep-inclusive (captured GPU metadata builder + 36 layers, where compatible)
  - Dynamic correctness gate (session 0): mutates both Q/K/V values AND tree topology
    (swapping trace_idx=0 -> trace_idx=16, both N=96 with different depths/ancestors)
    inside preallocated graph input buffers, replays the captured prep-inclusive graph,
    and verifies bit-exact equality vs fresh eager execution and FP64 dense reference parity.

Usage:
  python3 experiments/r8_cross_arch/exp_b_cuda_graph.py --session-id 0 --out-dir experiments/r8_cross_arch/raw_ada/exp_b
"""
from __future__ import annotations

import argparse
import gc
import json
import math
import os
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))

from src.pragmatic.env_utils import append_jsonl, configure_safe_env, provenance_dict

configure_safe_env()

import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

def _apply_rope_ll(q: torch.Tensor, k: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor):
    def rot(x):
        x1, x2 = x[..., : x.shape[-1] // 2], x[..., x.shape[-1] // 2 :]
        return torch.cat((-x2, x1), dim=-1)
    c, s = cos[:, None, :], sin[:, None, :]
    return (q * c) + (rot(q) * s), (k * c) + (rot(k) * s)
from src.journal_v2.kernels_v3 import dfs_compact_v3, grouped_walk_v3, orig_qattn_v3
from src.journal_v2.meta_cuda import (
    MetaWorkspace,
    build_anc_table_cuda,
    build_orig_qattn_meta_dfs_cuda,
    build_sdpa_mask_cuda,
)
from src.journal_v2.stats_and_telemetry import capture_gpu_telemetry

PRESELECTED_TRACES = [0, 7, 16, 19, 20, 27]  # 2 code (N=96,96), 2 nlg (N=96,96), 2 math (N=96,92)
PREFIX_LENGTHS = [64, 512, 1024]
BACKENDS = ["ours_gw_fused_v3", "ours_dfs_fused_v3", "ours_orig_qattn_fused_v3"]
SESSION_SEEDS = [98101, 98202, 98303, 98404, 98505]
MAX_SEQ = 1280


def describe_tree(parents: list[int], depths: list[int], bq: int = 16) -> dict[str, Any]:
    n = len(parents)
    anc_sets: list[set[int]] = []
    for i in range(n):
        s: set[int] = set()
        cur = i
        while True:
            s.add(cur)
            if parents[cur] == cur:
                break
            cur = parents[cur]
        anc_sets.append(s)
    unions = [len(set().union(*anc_sets[g0 : min(n, g0 + bq)])) for g0 in range(0, n, bq)]
    vis_pairs = sum(len(s) for s in anc_sets)
    return {
        "actual_n": n,
        "max_depth": max(depths),
        "mean_depth": round(float(np.mean(depths)), 3),
        "n_groups": len(unions),
        "max_union_size": max(unions),
        "mean_union_size": round(float(np.mean(unions)), 3),
        "total_visible_pairs": vis_pairs,
        "density_pct": round(100.0 * vis_pairs / (n * n), 3),
    }


def build_counterfactual_prefixes(
    all_steps: list[dict[str, Any]], sel_steps: list[dict[str, Any]], nl_ids: list[int], max_p: int = 1024
) -> dict[tuple[int, int], list[int]]:
    longest_by_cat: dict[str, list[tuple[int, list[int]]]] = defaultdict(list)
    for i in range(2, len(all_steps), 3):
        st = all_steps[i]
        longest_by_cat[st["category"]].append((int(st["prompt_idx"]), list(st["prefix_tokens"])))

    out: dict[tuple[int, int], list[int]] = {}
    for trace_idx, st in enumerate(sel_steps):
        cat = st["category"]
        p_idx = int(st["prompt_idx"])
        p_nat = list(st["prefix_tokens"])
        cat_list = longest_by_cat[cat]
        pos_in_cat = next(k for k, (pid, _) in enumerate(cat_list) if pid == p_idx)
        pool: list[int] = []
        for offset in range(1, len(cat_list) + 1):
            _, toks = cat_list[(pos_in_cat + offset) % len(cat_list)]
            pool.extend(toks)
            pool.extend(nl_ids)
        while len(pool) < max_p:
            pool = pool + pool

        for P in PREFIX_LENGTHS:
            if P <= len(p_nat):
                seq = p_nat[-P:]
            else:
                need = P - len(p_nat)
                seq = pool[-need:] + p_nat
            assert len(seq) == P
            out[(trace_idx, P)] = seq
    return out


def fp64_dense_tree_attention(
    q: torch.Tensor,
    kp: torch.Tensor,
    vp: torch.Tensor,
    kt: torch.Tensor,
    vt: torch.Tensor,
    parents: list[int],
    scale: float,
) -> torch.Tensor:
    _, N, Hq, D = q.shape
    Hkv = kp.shape[1]
    P = kp.shape[2]
    r = Hq // Hkv
    qf = q[0].double().transpose(0, 1)
    k_all = torch.cat([kp[0], kt[0].transpose(0, 1)], dim=1).double()
    v_all = torch.cat([vp[0], vt[0].transpose(0, 1)], dim=1).double()
    k_rep = k_all.repeat_interleave(r, dim=0)
    v_rep = v_all.repeat_interleave(r, dim=0)
    mask = torch.zeros((N, P + N), dtype=torch.bool, device=q.device)
    if P > 0:
        mask[:, :P] = True
    for i in range(N):
        cur = i
        while True:
            mask[i, P + cur] = True
            if parents[cur] == cur:
                break
            cur = parents[cur]
    scores = torch.matmul(qf, k_rep.transpose(-2, -1)) * scale
    scores = scores.masked_fill(~mask.unsqueeze(0), float("-inf"))
    probs = torch.softmax(scores, dim=-1)
    return torch.matmul(probs, v_rep).transpose(0, 1).unsqueeze(0)


def run_exp_b_session(
    *,
    session_id: int,
    out_dir: Path,
    model_path: str = "HuggingFaceTB/SmolLM3-3B",
    replay_path: Path = REPO_ROOT / ".cache/artifacts/final_confirmation/smollm3_fixed_steps.json",
    smoke: bool = False,
) -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    out_jsonl = out_dir / f"exp_b_s{session_id}.jsonl"
    meta_json = out_dir / f"exp_b_meta_s{session_id}.json"
    if out_jsonl.exists():
        out_jsonl.unlink()

    cap = json.loads(replay_path.read_text())["steps"]
    sel_steps = [cap[i] for i in range(0, len(cap), 3)]
    assert len(sel_steps) == 30

    tokenizer = AutoTokenizer.from_pretrained(model_path, local_files_only=True)
    nl_ids = tokenizer.encode("\n\n", add_special_tokens=False) or [198]
    cf_prefixes = build_counterfactual_prefixes(cap, sel_steps, nl_ids, max_p=1024)

    device = torch.device("cuda")
    dtype = torch.bfloat16
    telem_pre = capture_gpu_telemetry()

    hf_model = AutoModelForCausalLM.from_pretrained(
        model_path, dtype=dtype, device_map="cuda", local_files_only=True, use_kernels=False
    ).eval()
    for p in hf_model.parameters():
        p.requires_grad_(False)
    cfg = hf_model.config
    L = int(cfg.num_hidden_layers)
    hq = int(cfg.num_attention_heads)
    hkv = int(cfg.num_key_value_heads)
    d = int(getattr(cfg, "head_dim", None) or (cfg.hidden_size // hq))
    scale = 1.0 / math.sqrt(d)
    eps = float(cfg.rms_norm_eps)
    assert (L, hq, hkv, d) == (36, 16, 4, 128), f"Unexpected config: {(L, hq, hkv, d)}"

    layers = hf_model.model.layers
    embed = hf_model.model.embed_tokens

    k_cont = [torch.empty((1, hkv, MAX_SEQ, d), device=device, dtype=dtype) for _ in range(L)]
    v_cont = [torch.empty((1, hkv, MAX_SEQ, d), device=device, dtype=dtype) for _ in range(L)]
    ws = MetaWorkspace(device)
    # Preallocate persistent graph workspace buffers sized for max N=128
    ws.get_qattn_meta(1, 8, 128)
    ws.get_anc_table(1, 8, 128)

    e0 = torch.cuda.Event(enable_timing=True)
    e1 = torch.cuda.Event(enable_timing=True)

    @torch.no_grad()
    def prefill(pref_ids: list[int]) -> int:
        P = len(pref_ids)
        inp = torch.tensor(pref_ids, device=device, dtype=torch.long)
        pos = torch.arange(P, device=device, dtype=torch.long)
        cos, sin = hf_model.model.rotary_emb(
            torch.empty((1, P, cfg.hidden_size), device=device, dtype=dtype), pos.unsqueeze(0)
        )
        cos, sin = cos.squeeze(0), sin.squeeze(0)
        h = embed(inp)
        for li, lyr in enumerate(layers):
            u = F.rms_norm(h, (cfg.hidden_size,), lyr.input_layernorm.weight, eps)
            at = lyr.self_attn
            q = at.q_proj(u).view(P, hq, d)
            k = at.k_proj(u).view(P, hkv, d)
            v = at.v_proj(u).view(P, hkv, d)
            q, k = _apply_rope_ll(q, k, cos, sin)
            k_cont[li][0, :, :P, :].copy_(k.transpose(0, 1))
            v_cont[li][0, :, :P, :].copy_(v.transpose(0, 1))
            ao = (
                F.scaled_dot_product_attention(
                    q.transpose(0, 1).unsqueeze(0),
                    k_cont[li][:, :, :P],
                    v_cont[li][:, :, :P],
                    is_causal=True,
                    enable_gqa=True,
                )
                .squeeze(0)
                .transpose(0, 1)
            )
            h = h + at.o_proj(ao.contiguous().view(P, hq * d))
            u2 = F.rms_norm(h, (cfg.hidden_size,), lyr.post_attention_layernorm.weight, eps)
            ml = lyr.mlp
            h = h + ml.down_proj(F.silu(ml.gate_proj(u2)) * ml.up_proj(u2))
        return P

    @torch.no_grad()
    def capture_model_qkv(st: dict[str, Any], P: int) -> dict[str, Any]:
        pa = list(st["parents_dfs"])
        dp = list(st["depths_dfs"])
        n = len(pa)
        inp = torch.tensor(st["tree_tokens_dfs"], device=device, dtype=torch.long)
        pos = torch.tensor([P + x for x in dp], device=device, dtype=torch.long)
        cos, sin = hf_model.model.rotary_emb(
            torch.empty((1, n, cfg.hidden_size), device=device, dtype=dtype), pos.unsqueeze(0)
        )
        cos, sin = cos.squeeze(0), sin.squeeze(0)
        par_t = torch.tensor([pa], device=device, dtype=torch.int32)
        dep_t = torch.tensor([dp], device=device, dtype=torch.int32)
        pl_t = torch.tensor([P], device=device, dtype=torch.int32)
        sdpa_m = build_sdpa_mask_cuda(par_t, P, ws=ws)

        qs, kts, vts = [], [], []
        h = embed(inp)
        for li, lyr in enumerate(layers):
            u = F.rms_norm(h, (cfg.hidden_size,), lyr.input_layernorm.weight, eps)
            at = lyr.self_attn
            q = at.q_proj(u).view(n, hq, d)
            k = at.k_proj(u).view(n, hkv, d)
            v = at.v_proj(u).view(n, hkv, d)
            q, k = _apply_rope_ll(q, k, cos, sin)
            qs.append(q.contiguous().unsqueeze(0))
            kts.append(k.contiguous().unsqueeze(0))
            vts.append(v.contiguous().unsqueeze(0))
            k_cont[li][0, :, P : P + n].copy_(k.transpose(0, 1))
            v_cont[li][0, :, P : P + n].copy_(v.transpose(0, 1))
            ao = (
                F.scaled_dot_product_attention(
                    q.transpose(0, 1).unsqueeze(0),
                    k_cont[li][:, :, : P + n],
                    v_cont[li][:, :, : P + n],
                    attn_mask=sdpa_m,
                    enable_gqa=True,
                )
                .squeeze(0)
                .transpose(0, 1)
            )
            h = h + at.o_proj(ao.contiguous().view(n, hq * d))
            u2 = F.rms_norm(h, (cfg.hidden_size,), lyr.post_attention_layernorm.weight, eps)
            ml = lyr.mlp
            h = h + ml.down_proj(F.silu(ml.gate_proj(u2)) * ml.up_proj(u2))
        return {
            "pa": pa,
            "dp": dp,
            "P": P,
            "n": n,
            "par_t": par_t,
            "dep_t": dep_t,
            "pl_t": pl_t,
            "qs": qs,
            "kts": kts,
            "vts": vts,
            "kps": [k_cont[li][:, :, :P].clone() for li in range(L)],
            "vps": [v_cont[li][:, :, :P].clone() for li in range(L)],
        }

    def run_meta_into_ws(bk: str, par_t: torch.Tensor, dep_t: torch.Tensor) -> tuple[Any, ...]:
        if bk == "ours_orig_qattn_fused_v3":
            keys, bits, lens, _ = build_orig_qattn_meta_dfs_cuda(par_t, dep_t, bq=16, gh=4, cap=128, ws=ws)
            return (keys, bits, lens)
        elif bk == "ours_dfs_fused_v3":
            anc = build_anc_table_cuda(par_t, dep_t, bq=16, max_anc=128, ws=ws)
            return (anc,)
        elif bk == "ours_gw_fused_v3":
            return ()
        raise ValueError(bk)

    def run_36l_prepared(
        bk: str,
        qs: list[torch.Tensor],
        kps: list[torch.Tensor],
        vps: list[torch.Tensor],
        kts: list[torch.Tensor],
        vts: list[torch.Tensor],
        par_t: torch.Tensor,
        dep_t: torch.Tensor,
        pl_t: torch.Tensor,
        meta_tup: tuple[Any, ...],
        out_buf: torch.Tensor,
    ) -> None:
        if bk == "ours_orig_qattn_fused_v3":
            keys, bits, lens = meta_tup
            for li in range(L):
                orig_qattn_v3(
                    qs[li], kps[li], vps[li], kts[li], vts[li],
                    keys, bits, lens, out_buf, scale, fused_prefix=True, gh=4, pref_lens=pl_t,
                )
        elif bk == "ours_dfs_fused_v3":
            (anc,) = meta_tup
            for li in range(L):
                dfs_compact_v3(
                    qs[li], kps[li], vps[li], kts[li], vts[li],
                    dep_t, anc, out_buf, scale, fused_prefix=True, gh=4, pref_lens=pl_t,
                )
        elif bk == "ours_gw_fused_v3":
            for li in range(L):
                grouped_walk_v3(
                    qs[li], kps[li], vps[li], kts[li], vts[li],
                    par_t, out_buf, scale, fused_prefix=True, max_depth=128, pref_lens=pl_t,
                )

    def run_36l_prep_incl(
        bk: str,
        qs: list[torch.Tensor],
        kps: list[torch.Tensor],
        vps: list[torch.Tensor],
        kts: list[torch.Tensor],
        vts: list[torch.Tensor],
        par_t: torch.Tensor,
        dep_t: torch.Tensor,
        pl_t: torch.Tensor,
        out_buf: torch.Tensor,
    ) -> None:
        meta_tup = run_meta_into_ws(bk, par_t, dep_t)
        run_36l_prepared(bk, qs, kps, vps, kts, vts, par_t, dep_t, pl_t, meta_tup, out_buf)

    def capture_graph(fn) -> tuple[torch.cuda.CUDAGraph | None, float | None, str | None]:
        """Warm on non-default side stream (per PyTorch CUDA Graph rules), then capture."""
        try:
            s = torch.cuda.Stream()
            s.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(s):
                for _ in range(3):
                    fn()
            torch.cuda.current_stream().wait_stream(s)
            torch.cuda.synchronize()
            g = torch.cuda.CUDAGraph()
            t0 = time.perf_counter()
            with torch.cuda.graph(g):
                fn()
            torch.cuda.synchronize()
            cap_ms = (time.perf_counter() - t0) * 1000.0
            return g, cap_ms, None
        except Exception as exc:
            torch.cuda.synchronize()
            return None, None, f"{type(exc).__name__}: {exc}"

    def time_event_blocks(fn, *, n_blocks: int = 5, target_ms: float = 8.0, min_reps: int = 4, max_reps: int = 40) -> float:
        fn()
        torch.cuda.synchronize()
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

    def time_host_wall_us(fn, *, warmup: int = 2, reps: int = 11) -> float:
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

    # 1. Warm all 3 kernels across all P
    p_list = [64, 512] if smoke else list(PREFIX_LENGTHS)
    trace_list = [0, 16] if smoke else list(PRESELECTED_TRACES)
    print(f"[exp_b s{session_id}] Warming kernels across P={p_list}...", flush=True)
    for P in p_list:
        prefill(cf_prefixes[(0, P)])
        c0 = capture_model_qkv(sel_steps[0], P)
        out0 = torch.empty((1, c0["n"], hq, d), device=device, dtype=dtype)
        for bk in BACKENDS:
            run_36l_prep_incl(bk, c0["qs"], c0["kps"], c0["vps"], c0["kts"], c0["vts"], c0["par_t"], c0["dep_t"], c0["pl_t"], out0)
    torch.cuda.synchronize()

    # 2. Session-0 Dynamic Graph Replay Correctness Gate (value + tree-topology mutation!)
    dynamic_gate: dict[str, Any] = {}
    if session_id == 0:
        print("[exp_b s0] Running dynamic CUDA Graph mutation gate (swap trace 0 -> trace 16, both N=96)...", flush=True)
        gate_checks = []
        for P in p_list:
            prefill(cf_prefixes[(0, P)])
            c_a = capture_model_qkv(sel_steps[0], P)
            prefill(cf_prefixes[(16, P)])
            c_b = capture_model_qkv(sel_steps[16], P)
            assert c_a["n"] == c_b["n"] == 96
            assert c_a["pa"] != c_b["pa"], "Need distinct tree topologies for mutation test"

            # FP64 exact reference on layer 35 of mutated trace B
            ref_b_l35 = fp64_dense_tree_attention(
                c_b["qs"][L - 1], c_b["kps"][L - 1], c_b["vps"][L - 1],
                c_b["kts"][L - 1], c_b["vts"][L - 1], c_b["pa"], scale,
            )

            for bk in BACKENDS:
                # Fresh mutable graph input buffers initialized to trace A
                g_qs = [t.clone() for t in c_a["qs"]]
                g_kps = [t.clone() for t in c_a["kps"]]
                g_vps = [t.clone() for t in c_a["vps"]]
                g_kts = [t.clone() for t in c_a["kts"]]
                g_vts = [t.clone() for t in c_a["vts"]]
                g_par = c_a["par_t"].clone()
                g_dep = c_a["dep_t"].clone()
                g_pl = c_a["pl_t"].clone()
                g_out = torch.empty_like(g_qs[0])

                g_tot, cap_ms, err = capture_graph(
                    lambda: run_36l_prep_incl(bk, g_qs, g_kps, g_vps, g_kts, g_vts, g_par, g_dep, g_pl, g_out)
                )
                assert g_tot is not None, f"Prep-inclusive graph capture failed for {bk} at P={P}: {err}"

                # Replay on trace A first and verify eager match
                g_out.zero_()
                g_tot.replay()
                torch.cuda.synchronize()
                out_a_graph = g_out.clone()
                out_a_eager = torch.empty_like(g_out)
                run_36l_prep_incl(bk, g_qs, g_kps, g_vps, g_kts, g_vts, g_par, g_dep, g_pl, out_a_eager)
                torch.cuda.synchronize()
                diff_a = float((out_a_graph - out_a_eager).abs().max().item())

                # NOW mutate ALL 36 layers' Q/K/V AND tree parents/depths IN-PLACE to trace B!
                for li in range(L):
                    g_qs[li].copy_(c_b["qs"][li])
                    g_kps[li].copy_(c_b["kps"][li])
                    g_vps[li].copy_(c_b["vps"][li])
                    g_kts[li].copy_(c_b["kts"][li])
                    g_vts[li].copy_(c_b["vts"][li])
                g_par.copy_(c_b["par_t"])
                g_dep.copy_(c_b["dep_t"])
                g_out.zero_()
                g_tot.replay()
                torch.cuda.synchronize()
                out_b_graph = g_out.clone()

                # Fresh eager execution on trace B
                out_b_eager = torch.empty_like(g_out)
                run_36l_prep_incl(bk, c_b["qs"], c_b["kps"], c_b["vps"], c_b["kts"], c_b["vts"], c_b["par_t"], c_b["dep_t"], c_b["pl_t"], out_b_eager)
                torch.cuda.synchronize()

                diff_b_vs_eager = float((out_b_graph - out_b_eager).abs().max().item())
                diff_b_vs_a = float((out_b_graph - out_a_graph).abs().max().item())
                diff_b_vs_fp64 = float((out_b_graph.double() - ref_b_l35).abs().max().item())
                assert diff_a == 0.0, f"Trace A graph vs eager mismatch: {diff_a}"
                assert diff_b_vs_eager == 0.0, f"Mutated trace B graph vs eager mismatch: {diff_b_vs_eager}"
                assert diff_b_vs_a > 1e-2, f"Graph output did not change after mutation: {diff_b_vs_a}"
                assert diff_b_vs_fp64 <= 2.5e-2, f"Mutated trace B FP64 diff exceeded: {diff_b_vs_fp64}"

                gate_checks.append({
                    "P": P,
                    "backend": bk,
                    "capture_ms": round(float(cap_ms), 3),
                    "trace_a_graph_vs_eager_max_abs": diff_a,
                    "mutated_b_graph_vs_eager_max_abs": diff_b_vs_eager,
                    "mutated_b_vs_a_max_abs": round(diff_b_vs_a, 5),
                    "mutated_b_vs_fp64_max_abs": round(diff_b_vs_fp64, 6),
                })
                del g_tot
            torch.cuda.empty_cache()
        dynamic_gate = {
            "passed": True,
            "n_checks": len(gate_checks),
            "max_mutated_graph_vs_eager": max(c["mutated_b_graph_vs_eager_max_abs"] for c in gate_checks),
            "max_mutated_vs_fp64": max(c["mutated_b_vs_fp64_max_abs"] for c in gate_checks),
            "checks": gate_checks,
        }
        print(
            f"[exp_b s0] PASS dynamic mutation gate: {len(gate_checks)} checks, "
            f"mutated_graph_vs_eager={dynamic_gate['max_mutated_graph_vs_eager']}, "
            f"mutated_vs_fp64={dynamic_gate['max_mutated_vs_fp64']:.6f}",
            flush=True,
        )

    # 3. Main timed sweep: 6 traces x 3 P x 3 backends (eager vs CUDA Graph)
    rng = np.random.default_rng(SESSION_SEEDS[session_id])
    t_sess0 = time.perf_counter()

    for t_ord_i, trace_idx in enumerate(trace_list):
        st = sel_steps[trace_idx]
        tdesc = describe_tree(list(st["parents_dfs"]), list(st["depths_dfs"]))
        p_order = list(p_list)
        rng.shuffle(p_order)

        for p_ord_i, P in enumerate(p_order):
            prefill(cf_prefixes[(trace_idx, P)])
            cap_d = capture_model_qkv(st, P)
            out_buf = torch.empty((1, cap_d["n"], hq, d), device=device, dtype=dtype)

            bk_order = list(BACKENDS)
            rng.shuffle(bk_order)
            mode_first = "eager_first" if ((session_id + t_ord_i + p_ord_i) % 2 == 0) else "graph_first"

            cell_res: dict[str, Any] = {}
            for bk in bk_order:
                meta_tup = run_meta_into_ws(bk, cap_d["par_t"], cap_d["dep_t"])
                torch.cuda.synchronize()

                # Capture prepared-only graph AND prep-inclusive graph
                g_exec, cap_exec_ms, err_exec = capture_graph(
                    lambda: run_36l_prepared(
                        bk, cap_d["qs"], cap_d["kps"], cap_d["vps"], cap_d["kts"], cap_d["vts"],
                        cap_d["par_t"], cap_d["dep_t"], cap_d["pl_t"], meta_tup, out_buf,
                    )
                )
                g_tot, cap_tot_ms, err_tot = capture_graph(
                    lambda: run_36l_prep_incl(
                        bk, cap_d["qs"], cap_d["kps"], cap_d["vps"], cap_d["kts"], cap_d["vts"],
                        cap_d["par_t"], cap_d["dep_t"], cap_d["pl_t"], out_buf,
                    )
                )

                def _measure_eager() -> dict[str, float]:
                    ex_ev = time_event_blocks(
                        lambda: run_36l_prepared(
                            bk, cap_d["qs"], cap_d["kps"], cap_d["vps"], cap_d["kts"], cap_d["vts"],
                            cap_d["par_t"], cap_d["dep_t"], cap_d["pl_t"], meta_tup, out_buf,
                        )
                    )
                    ex_hw = time_host_wall_us(
                        lambda: run_36l_prepared(
                            bk, cap_d["qs"], cap_d["kps"], cap_d["vps"], cap_d["kts"], cap_d["vts"],
                            cap_d["par_t"], cap_d["dep_t"], cap_d["pl_t"], meta_tup, out_buf,
                        )
                    )
                    tot_ev = time_event_blocks(
                        lambda: run_36l_prep_incl(
                            bk, cap_d["qs"], cap_d["kps"], cap_d["vps"], cap_d["kts"], cap_d["vts"],
                            cap_d["par_t"], cap_d["dep_t"], cap_d["pl_t"], out_buf,
                        )
                    )
                    tot_hw = time_host_wall_us(
                        lambda: run_36l_prep_incl(
                            bk, cap_d["qs"], cap_d["kps"], cap_d["vps"], cap_d["kts"], cap_d["vts"],
                            cap_d["par_t"], cap_d["dep_t"], cap_d["pl_t"], out_buf,
                        )
                    )
                    return {
                        "eager_exec_36l_ev_us": round(ex_ev, 3),
                        "eager_exec_36l_hw_us": round(ex_hw, 3),
                        "eager_total_36l_ev_us": round(tot_ev, 3),
                        "eager_total_36l_hw_us": round(tot_hw, 3),
                    }

                def _measure_graph() -> dict[str, Any]:
                    out_g: dict[str, Any] = {
                        "exec_capture_ok": g_exec is not None,
                        "total_capture_ok": g_tot is not None,
                        "capture_exec_ms": round(float(cap_exec_ms), 3) if cap_exec_ms is not None else None,
                        "capture_total_ms": round(float(cap_tot_ms), 3) if cap_tot_ms is not None else None,
                        "capture_exec_err": err_exec,
                        "capture_total_err": err_tot,
                    }
                    if g_exec is not None:
                        out_g["graph_exec_36l_ev_us"] = round(time_event_blocks(g_exec.replay), 3)
                        out_g["graph_exec_36l_hw_us"] = round(time_host_wall_us(g_exec.replay), 3)
                    else:
                        out_g["graph_exec_36l_ev_us"] = None
                        out_g["graph_exec_36l_hw_us"] = None
                    if g_tot is not None:
                        out_g["graph_total_36l_ev_us"] = round(time_event_blocks(g_tot.replay), 3)
                        out_g["graph_total_36l_hw_us"] = round(time_host_wall_us(g_tot.replay), 3)
                    else:
                        out_g["graph_total_36l_ev_us"] = None
                        out_g["graph_total_36l_hw_us"] = None
                    return out_g

                if mode_first == "eager_first":
                    em = _measure_eager()
                    gm = _measure_graph()
                else:
                    gm = _measure_graph()
                    em = _measure_eager()

                cell_res[bk] = {**em, **gm}
                if g_exec is not None:
                    del g_exec
                if g_tot is not None:
                    del g_tot

            append_jsonl(
                out_jsonl,
                {
                    "session_id": session_id,
                    "trace_idx": trace_idx,
                    "prompt_idx": int(st["prompt_idx"]),
                    "category": st["category"],
                    "P": P,
                    "mode_order": mode_first,
                    "backend_order": bk_order,
                    "tree": tdesc,
                    "results": cell_res,
                },
            )
            del cap_d
            torch.cuda.empty_cache()

        print(
            f"[exp_b s{session_id}] trace {t_ord_i + 1}/{len(trace_list)} "
            f"(idx={trace_idx}, {st['category']}, N={tdesc['actual_n']}) "
            f"elapsed={time.perf_counter() - t_sess0:.1f}s",
            flush=True,
        )

    telem_post = capture_gpu_telemetry()
    meta_payload = {
        "protocol_id": "r8_exp_b_cuda_graph_v1",
        "session_id": session_id,
        "seed": SESSION_SEEDS[session_id],
        "smoke": smoke,
        "elapsed_s": round(time.perf_counter() - t_sess0, 2),
        "provenance": provenance_dict(),
        "telemetry_pre": telem_pre,
        "telemetry_post": telem_post,
        "dynamic_mutation_gate": dynamic_gate if session_id == 0 else {"note": "run in session 0"},
    }
    meta_json.write_text(json.dumps(meta_payload, indent=2) + "\n")
    print(f"[exp_b s{session_id}] DONE in {meta_payload['elapsed_s']:.1f}s -> {out_jsonl}", flush=True)
    return meta_payload


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--session-id", type=int, required=True, choices=[0, 1, 2, 3, 4])
    ap.add_argument("--out-dir", type=str, default="experiments/r8_cross_arch/raw_ada/exp_b")
    ap.add_argument("--model-path", type=str, default="HuggingFaceTB/SmolLM3-3B")
    ap.add_argument("--replay-path", type=str, default=str(REPO_ROOT / ".cache/artifacts/final_confirmation/smollm3_fixed_steps.json"))
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()
    run_exp_b_session(
        session_id=args.session_id,
        out_dir=Path(args.out_dir),
        model_path=args.model_path,
        replay_path=Path(args.replay_path),
        smoke=args.smoke,
    )


if __name__ == "__main__":
    main()
