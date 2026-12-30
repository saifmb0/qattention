"""R8 Experiment A: Prefix Length x Execution Context Replication (H100 / B200).

Exact replication of frozen R7 protocol `r7_small_tree_prefix_context_crossover_v1`:
  - Pretrained HuggingFaceTB/SmolLM3-3B (BF16, L=36, Hq=16, Hkv=4, D=128, Gh=4)
  - B = 1, identical 30 held-out real speculative trees (10 code, 10 nlg, 10 math; N in [77, 96])
  - Counterfactual prefix-length sweep: P in {32, 64, 128, 256, 512, 1024}
  - 3 QAttention v3 kernels with identical flags: Grouped Walk, DFS Compact, Bounded Bitmap Compaction
  - 2 matched execution contexts sharing identical model-derived KV buffers and strides (MAX_SEQ=1280):
      1. standalone_36l (36 distinct model-derived post-RoPE per-layer Q/K_t/V_t + prefix KV slices)
      2. interleaved_model (complete 36-layer SmolLM3-3B verification; uninstrumented primary pass
         + separate post-pass non-stalling 36-event-pair attention profiling)
  - 5 independent fresh OS subprocess sessions (`--session-id 0..4`).

Usage:
  python3 experiments/r8_cross_arch/exp_a_prefix_context.py --session-id 0 --out-dir ... --model-path ...
"""
from __future__ import annotations

import argparse
import json
import math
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

PREFIX_LENGTHS = [32, 64, 128, 256, 512, 1024]
BACKENDS = ["ours_gw_fused_v3", "ours_dfs_fused_v3", "ours_orig_qattn_fused_v3"]
SESSION_SEEDS = [97001, 97102, 97203, 97304, 97405]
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
    all_steps: list[dict[str, Any]], sel_steps: list[dict[str, Any]], nl_ids: list[int]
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
        while len(pool) < max(PREFIX_LENGTHS):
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


def run_exp_a_session(
    *,
    session_id: int,
    out_dir: Path,
    model_path: str = "HuggingFaceTB/SmolLM3-3B",
    replay_path: Path = REPO_ROOT / ".cache/artifacts/final_confirmation/smollm3_fixed_steps.json",
    smoke: bool = False,
) -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    out_jsonl = out_dir / f"exp_a_s{session_id}.jsonl"
    meta_json = out_dir / f"exp_a_meta_s{session_id}.json"
    if out_jsonl.exists():
        out_jsonl.unlink()

    cap = json.loads(replay_path.read_text())["steps"]
    sel_steps = [cap[i] for i in range(0, len(cap), 3)]
    assert len(sel_steps) == 30

    tokenizer = AutoTokenizer.from_pretrained(model_path, local_files_only=True)
    nl_ids = tokenizer.encode("\n\n", add_special_tokens=False) or [198]
    cf_prefixes = build_counterfactual_prefixes(cap, sel_steps, nl_ids)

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
    final_norm = hf_model.model.norm
    lm_head = hf_model.lm_head

    k_cont = [torch.empty((1, hkv, MAX_SEQ, d), device=device, dtype=dtype) for _ in range(L)]
    v_cont = [torch.empty((1, hkv, MAX_SEQ, d), device=device, dtype=dtype) for _ in range(L)]
    o_buf = torch.empty((1, 128, hq, d), device=device, dtype=dtype)
    ws = MetaWorkspace(device)

    ev_a0 = [torch.cuda.Event(enable_timing=True) for _ in range(L)]
    ev_a1 = [torch.cuda.Event(enable_timing=True) for _ in range(L)]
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

    def stage_trace(st: dict[str, Any], P: int) -> dict[str, Any]:
        pa = list(st["parents_dfs"])
        dp = list(st["depths_dfs"])
        n = len(pa)
        inp = torch.tensor(st["tree_tokens_dfs"], device=device, dtype=torch.long)
        pos = torch.tensor([P + x for x in dp], device=device, dtype=torch.long)
        cos, sin = hf_model.model.rotary_emb(
            torch.empty((1, n, cfg.hidden_size), device=device, dtype=dtype), pos.unsqueeze(0)
        )
        return {
            "pa": pa,
            "dp": dp,
            "P": P,
            "n": n,
            "par_t": torch.tensor([pa], device=device, dtype=torch.int32),
            "dep_t": torch.tensor([dp], device=device, dtype=torch.int32),
            "pl_t": torch.tensor([P], device=device, dtype=torch.int32),
            "inp": inp,
            "cos": cos.squeeze(0),
            "sin": sin.squeeze(0),
        }

    @torch.no_grad()
    def capture_model_qkv_and_sdpa_ref(
        staged: dict[str, Any]
    ) -> tuple[list[torch.Tensor], list[torch.Tensor], list[torch.Tensor], list[int]]:
        n = staged["n"]
        P = staged["P"]
        sdpa_m = build_sdpa_mask_cuda(staged["par_t"], P, ws=ws)
        qs, kts, vts = [], [], []
        h = embed(staged["inp"])
        cos, sin = staged["cos"], staged["sin"]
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
        logits = lm_head(F.rms_norm(h, (cfg.hidden_size,), final_norm.weight, eps))
        return qs, kts, vts, logits.argmax(dim=-1).tolist()

    def prep_meta(bk: str, staged: dict[str, Any]) -> dict[str, Any]:
        m: dict[str, Any] = {"pl_t": staged["pl_t"], "dep_t": staged["dep_t"], "par_t": staged["par_t"]}
        if bk == "ours_orig_qattn_fused_v3":
            m["keys"], m["bits"], m["lens"], _ = build_orig_qattn_meta_dfs_cuda(
                staged["par_t"], staged["dep_t"], bq=16, gh=4, cap=128, ws=ws
            )
        elif bk == "ours_dfs_fused_v3":
            m["anc"] = build_anc_table_cuda(staged["par_t"], staged["dep_t"], bq=16, max_anc=128, ws=ws)
        elif bk == "ours_gw_fused_v3":
            pass
        else:
            raise ValueError(bk)
        return m

    def run_single_layer(
        bk: str,
        q4: torch.Tensor,
        kp: torch.Tensor,
        vp: torch.Tensor,
        k4: torch.Tensor,
        v4: torch.Tensor,
        meta: dict[str, Any],
        out_slice: torch.Tensor,
    ) -> None:
        if bk == "ours_orig_qattn_fused_v3":
            orig_qattn_v3(
                q4, kp, vp, k4, v4, meta["keys"], meta["bits"], meta["lens"],
                out_slice, scale, fused_prefix=True, gh=4, pref_lens=meta["pl_t"],
            )
        elif bk == "ours_gw_fused_v3":
            grouped_walk_v3(
                q4, kp, vp, k4, v4, meta["par_t"],
                out_slice, scale, fused_prefix=True, max_depth=128, pref_lens=meta["pl_t"],
            )
        elif bk == "ours_dfs_fused_v3":
            dfs_compact_v3(
                q4, kp, vp, k4, v4, meta["dep_t"], meta["anc"],
                out_slice, scale, fused_prefix=True, gh=4, pref_lens=meta["pl_t"],
            )

    @torch.no_grad()
    def run_standalone_36l(
        bk: str,
        qs: list[torch.Tensor],
        kts: list[torch.Tensor],
        vts: list[torch.Tensor],
        P: int,
        n: int,
        meta: dict[str, Any],
    ) -> None:
        out_slice = o_buf[:, :n]
        for li in range(L):
            run_single_layer(bk, qs[li], k_cont[li][:, :, :P], v_cont[li][:, :, :P], kts[li], vts[li], meta, out_slice)

    @torch.no_grad()
    def run_interleaved(
        bk: str,
        staged: dict[str, Any],
        meta: dict[str, Any],
        *,
        record_attn_events: bool = False,
        return_preds: bool = False,
        return_layer0_out: bool = False,
    ) -> Any:
        n = staged["n"]
        P = staged["P"]
        cos, sin = staged["cos"], staged["sin"]
        out_slice = o_buf[:, :n]
        ao_b = o_buf[0, :n]
        l0_copy = None
        h = embed(staged["inp"])
        for li, lyr in enumerate(layers):
            u = F.rms_norm(h, (cfg.hidden_size,), lyr.input_layernorm.weight, eps)
            at = lyr.self_attn
            q = at.q_proj(u).view(n, hq, d)
            k = at.k_proj(u).view(n, hkv, d)
            v = at.v_proj(u).view(n, hkv, d)
            q, k = _apply_rope_ll(q, k, cos, sin)
            q4 = q.contiguous().unsqueeze(0)
            k4 = k.contiguous().unsqueeze(0)
            v4 = v.contiguous().unsqueeze(0)
            if record_attn_events:
                ev_a0[li].record()
            run_single_layer(bk, q4, k_cont[li][:, :, :P], v_cont[li][:, :, :P], k4, v4, meta, out_slice)
            if record_attn_events:
                ev_a1[li].record()
            if return_layer0_out and li == 0:
                l0_copy = out_slice.clone()
            h = h + at.o_proj(ao_b.contiguous().view(n, hq * d))
            u2 = F.rms_norm(h, (cfg.hidden_size,), lyr.post_attention_layernorm.weight, eps)
            ml = lyr.mlp
            h = h + ml.down_proj(F.silu(ml.gate_proj(u2)) * ml.up_proj(u2))
        logits = lm_head(F.rms_norm(h, (cfg.hidden_size,), final_norm.weight, eps))
        if return_layer0_out:
            return l0_copy
        if return_preds:
            return logits.argmax(dim=-1).tolist()
        return None

    p_list = [64, 512] if smoke else list(PREFIX_LENGTHS)
    trace_indices = [0, 10] if smoke else list(range(len(sel_steps)))

    print(f"[exp_a s{session_id}] Warming all 3 kernels across P={p_list} and both contexts...", flush=True)
    for P in p_list:
        prefill(cf_prefixes[(0, P)])
        st0 = stage_trace(sel_steps[0], P)
        qs0, kts0, vts0, _ = capture_model_qkv_and_sdpa_ref(st0)
        for bk in BACKENDS:
            m0 = prep_meta(bk, st0)
            run_standalone_36l(bk, qs0, kts0, vts0, P, st0["n"], m0)
            run_interleaved(bk, st0, m0)
    torch.cuda.synchronize()

    correctness_report: dict[str, Any] = {}
    if session_id == 0:
        print("[exp_a s0] Running pre-timing FP64 dense reference + layer-0 bit-exact parity gate...", flush=True)
        fp64_checks = []
        max_abs_overall = 0.0
        max_l0_diff = 0.0
        gate_traces = (0,) if smoke else (0, 10, 20)
        for t_idx in gate_traces:
            for P in p_list:
                prefill(cf_prefixes[(t_idx, P)])
                stg = stage_trace(sel_steps[t_idx], P)
                qs, kts, vts, _ = capture_model_qkv_and_sdpa_ref(stg)
                for li in (0, 35):
                    ref_f64 = fp64_dense_tree_attention(
                        qs[li], k_cont[li][:, :, :P], v_cont[li][:, :, :P], kts[li], vts[li], stg["pa"], scale
                    )
                    ref_norm = float(torch.linalg.norm(ref_f64).item())
                    for bk in BACKENDS:
                        m = prep_meta(bk, stg)
                        out_s = torch.empty((1, stg["n"], hq, d), device=device, dtype=dtype)
                        run_single_layer(bk, qs[li], k_cont[li][:, :, :P], v_cont[li][:, :, :P], kts[li], vts[li], m, out_s)
                        diff = (out_s.double() - ref_f64).abs()
                        mabs = float(diff.max().item())
                        rl2 = float(torch.linalg.norm(diff).item() / max(ref_norm, 1e-12))
                        max_abs_overall = max(max_abs_overall, mabs)
                        assert mabs <= 2.5e-2, f"BF16 tolerance exceeded: trace={t_idx} P={P} li={li} {bk} max_abs={mabs}"
                        l0_diff = None
                        if li == 0:
                            l0_int = run_interleaved(bk, stg, m, return_layer0_out=True)
                            l0_diff = float((out_s - l0_int).abs().max().item())
                            max_l0_diff = max(max_l0_diff, l0_diff)
                            assert l0_diff == 0.0, f"Layer-0 standalone vs interleaved mismatch: {l0_diff}"
                        fp64_checks.append({
                            "trace_idx": t_idx, "category": sel_steps[t_idx]["category"],
                            "P": P, "layer": li, "backend": bk,
                            "max_abs_vs_fp64": round(mabs, 6), "rel_l2_vs_fp64": round(rl2, 6),
                            "layer0_standalone_vs_interleaved_max_abs": l0_diff,
                        })
        correctness_report = {
            "n_fp64_checks": len(fp64_checks),
            "max_abs_vs_fp64_bf16": round(max_abs_overall, 6),
            "max_layer0_standalone_vs_interleaved_diff": max_l0_diff,
            "passed_fp64_gate": True,
            "checks": fp64_checks,
        }
        print(f"[exp_a s0] PASS pre-timing gate: {len(fp64_checks)} FP64 checks, max_abs={max_abs_overall:.6f}, layer0={max_l0_diff}", flush=True)

    rng = np.random.default_rng(SESSION_SEEDS[session_id])
    t_sess0 = time.perf_counter()

    def time_event_blocks(fn, *, n_blocks: int = 5, target_ms: float = 6.0, min_reps: int = 2, max_reps: int = 20) -> float:
        fn()
        torch.cuda.synchronize()
        e0.record()
        fn()
        e1.record()
        torch.cuda.synchronize()
        one_ms = max(0.02, float(e0.elapsed_time(e1)))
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

    def time_host_wall_us(fn, *, warmup: int = 1, reps: int = 5) -> float:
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

    for trace_idx in trace_indices:
        st = sel_steps[trace_idx]
        tdesc = describe_tree(list(st["parents_dfs"]), list(st["depths_dfs"]))
        p_order = list(p_list)
        rng.shuffle(p_order)

        for p_ord_i, P in enumerate(p_order):
            prefill(cf_prefixes[(trace_idx, P)])
            staged = stage_trace(st, P)
            qs, kts, vts, sdpa_preds = capture_model_qkv_and_sdpa_ref(staged)

            bk_order = list(BACKENDS)
            rng.shuffle(bk_order)
            ctx_first = "standalone_first" if ((session_id + trace_idx + p_ord_i) % 2 == 0) else "interleaved_first"

            cell_results: dict[str, dict[str, Any]] = {}
            for bk in bk_order:
                if bk == "ours_gw_fused_v3":
                    prep_ev_us = 0.0
                    prep_hw_us = 0.0
                    meta = prep_meta(bk, staged)
                else:
                    pe_vals = []
                    for _ in range(5):
                        e0.record()
                        for _ in range(10):
                            meta = prep_meta(bk, staged)
                        e1.record()
                        torch.cuda.synchronize()
                        pe_vals.append(float(e0.elapsed_time(e1)) * 1000.0 / 10.0)
                    prep_ev_us = float(np.median(pe_vals))
                    prep_hw_us = time_host_wall_us(lambda: prep_meta(bk, staged), warmup=1, reps=5)
                    meta = prep_meta(bk, staged)

                def _measure_standalone() -> dict[str, float]:
                    ex_ev = time_event_blocks(
                        lambda: run_standalone_36l(bk, qs, kts, vts, P, staged["n"], meta),
                        n_blocks=5, target_ms=6.0, min_reps=2, max_reps=20,
                    )
                    tot_ev = time_event_blocks(
                        lambda: run_standalone_36l(bk, qs, kts, vts, P, staged["n"], prep_meta(bk, staged)),
                        n_blocks=5, target_ms=6.0, min_reps=2, max_reps=20,
                    )
                    tot_hw = time_host_wall_us(
                        lambda: run_standalone_36l(bk, qs, kts, vts, P, staged["n"], prep_meta(bk, staged)),
                        warmup=1, reps=5,
                    )
                    return {
                        "standalone_exec_36l_ev_us": round(ex_ev, 3),
                        "standalone_total_36l_ev_us": round(tot_ev, 3),
                        "standalone_total_36l_hw_us": round(tot_hw, 3),
                    }

                def _measure_interleaved() -> dict[str, Any]:
                    run_interleaved(bk, staged, meta)
                    torch.cuda.synchronize()
                    ve_vals = []
                    for _ in range(4):
                        e0.record()
                        run_interleaved(bk, staged, meta)
                        e1.record()
                        torch.cuda.synchronize()
                        ve_vals.append(float(e0.elapsed_time(e1)))
                    ver_ev_ms = float(np.median(ve_vals))

                    tot_hw_ms = time_host_wall_us(
                        lambda: run_interleaved(bk, staged, prep_meta(bk, staged)),
                        warmup=1, reps=5,
                    ) / 1000.0

                    attn_vals = []
                    for _ in range(2):
                        run_interleaved(bk, staged, meta, record_attn_events=True)
                        torch.cuda.synchronize()
                        attn_vals.append(sum(float(ev_a0[li].elapsed_time(ev_a1[li])) for li in range(L)))
                    int_attn_ev_ms = float(np.median(attn_vals))

                    argmax_agree = None
                    if session_id == 0:
                        preds = run_interleaved(bk, staged, meta, return_preds=True)
                        argmax_agree = int(sum(1 for a, b in zip(preds, sdpa_preds) if a == b))

                    return {
                        "interleaved_verify_ev_ms": round(ver_ev_ms, 4),
                        "interleaved_total_step_hw_ms": round(tot_hw_ms, 4),
                        "interleaved_attn_36l_ev_ms": round(int_attn_ev_ms, 4),
                        "interleaved_attn_frac": round(int_attn_ev_ms / tot_hw_ms, 5),
                        "argmax_match_vs_sdpa": argmax_agree,
                    }

                if ctx_first == "standalone_first":
                    st_m = _measure_standalone()
                    in_m = _measure_interleaved()
                else:
                    in_m = _measure_interleaved()
                    st_m = _measure_standalone()

                cell_results[bk] = {
                    "prep_ev_us": round(prep_ev_us, 3),
                    "prep_hw_us": round(prep_hw_us, 3),
                    **st_m,
                    **in_m,
                }

            append_jsonl(
                out_jsonl,
                {
                    "session_id": session_id,
                    "trace_idx": trace_idx,
                    "prompt_idx": int(st["prompt_idx"]),
                    "category": st["category"],
                    "step_idx": int(st["step_idx"]),
                    "p_natural": len(st["prefix_tokens"]),
                    "P": P,
                    "context_order": ctx_first,
                    "backend_order": bk_order,
                    "tree": tdesc,
                    "results": cell_results,
                },
            )

        if (trace_idx + 1) % 6 == 0 or trace_idx == trace_indices[0]:
            elapsed = time.perf_counter() - t_sess0
            print(f"[exp_a s{session_id}] trace {trace_idx + 1}/{len(trace_indices)} ({st['category']}, N={tdesc['actual_n']}) in {elapsed:.1f}s", flush=True)

    telem_post = capture_gpu_telemetry()
    meta_payload = {
        "protocol_id": "r8_exp_a_prefix_context_v1",
        "session_id": session_id,
        "seed": SESSION_SEEDS[session_id],
        "smoke": smoke,
        "elapsed_s": round(time.perf_counter() - t_sess0, 2),
        "provenance": provenance_dict(),
        "telemetry_pre": telem_pre,
        "telemetry_post": telem_post,
        "correctness_gate": correctness_report if session_id == 0 else {"note": "run in session 0"},
    }
    meta_json.write_text(json.dumps(meta_payload, indent=2) + "\n")
    print(f"[exp_a s{session_id}] DONE in {meta_payload['elapsed_s']:.1f}s -> {out_jsonl}", flush=True)
    return meta_payload


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--session-id", type=int, required=True, choices=[0, 1, 2, 3, 4])
    ap.add_argument("--out-dir", type=str, required=True)
    ap.add_argument("--model-path", type=str, default="HuggingFaceTB/SmolLM3-3B")
    ap.add_argument("--replay-path", type=str, default=str(REPO_ROOT / ".cache/artifacts/final_confirmation/smollm3_fixed_steps.json"))
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()
    run_exp_a_session(
        session_id=args.session_id,
        out_dir=Path(args.out_dir),
        model_path=args.model_path,
        replay_path=Path(args.replay_path),
        smoke=args.smoke,
    )


if __name__ == "__main__":
    main()
