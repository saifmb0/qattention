"""R8 Experiment C: Specialized External Baseline Generalization (H100 / B200).

Part C1 (`attn_p512`):
  - Exact 6 representative Figure 9 configurations:
      B=1: N32_code (id=0), N96_code (id=2), N192_code (id=4)
      B=4 heterogeneous: B4_N32_het ([0,5,60,120]), B4_N96_het ([2,7,62,122]), B4_N192_het ([4,9,64,124])
  - P = 512, BF16, D = 128, Hq = 16, Hkv = 4, L = 36 distinct model-derived SmolLM3-3B layers.
  - Backends:
      * ours_gw_fused_v3, ours_dfs_fused_v3, ours_orig_qattn_fused_v3
      * rel_sdpa_cuda_mask (PyTorch SDPA + CUDA mask)
      * rel_spancast_cuda_mask (Spancast + CUDA bitmask)
      * flashmask_v4_native_gpu_prep (Official FlashMask-4 CuTe DSL PyTorch SM90/SM100 + GPU 2ch CUDA builder)
      * flashmask_v4_native_cpu_prep (CPU-prep FlashMask-4 control)
      * fasttree_split (pinned 167928b5 Triton)
      * binflash_split_gqa (pinned 24783174 Triton)

Part C2 (`verify_natural_30`):
  - Exact 30 naturally captured SmolLM3-3B verification steps (P_natural in [31, 159], strictly
    distinct from counterfactual Exp A) across all compatible backends (excl. CPU-prep control).
  - Uninstrumented full-step host wall time + CUDA event verification time + separate 36-event
    attention profiling + session-0 argmax parity vs SDPA.

Every external baseline undergoes a pre-timing compatibility + FP64 correctness gate on session 0.
Incompatible baselines are cleanly logged with exact error traces and skipped without crashing.

Usage:
  python3 experiments/r8_cross_arch/exp_c_specialized_baselines.py --session-id 0 --out-dir ...
"""
from __future__ import annotations

import argparse
import gc
import io
import json
import math
import os
import sys
import time
import traceback
from contextlib import redirect_stdout
from pathlib import Path
from types import SimpleNamespace
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from src.pragmatic.env_utils import append_jsonl, configure_safe_env, provenance_dict

configure_safe_env()

import numpy as np
import torch
import torch.nn.functional as F
import triton
from transformers import AutoModelForCausalLM, AutoTokenizer

from flashmask_v4_torch_meta import (
    TorchFlashMaskWorkspace,
    build_flashmask_2ch_cpu_torch,
    build_flashmask_2ch_cuda_torch,
)
def _apply_rope_ll(q: torch.Tensor, k: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor):
    def rot(x):
        x1, x2 = x[..., : x.shape[-1] // 2], x[..., x.shape[-1] // 2 :]
        return torch.cat((-x2, x1), dim=-1)
    c, s = cos[:, None, :], sin[:, None, :]
    return (q * c) + (rot(q) * s), (k * c) + (rot(k) * s)
from src.journal_v2.kernels_v3 import dfs_compact_v3, grouped_walk_v3, orig_qattn_v3, prefix_lse_v3
from src.journal_v2.meta_cuda import (
    MetaWorkspace,
    build_anc_table_cuda,
    build_orig_qattn_meta_dfs_cuda,
    build_sdpa_mask_cuda,
    build_spancast_bitmask_cuda,
)
from src.journal_v2.stats_and_telemetry import capture_gpu_telemetry
from src.pragmatic.kernels.baselines import spancast_dense_tree_part
from src.ragged_attn import _fused_lse_merge_kernel

HQ, HKV, D, P_ATTN, L_ATTN = 16, 4, 128, 512, 36
SCALE = 1.0 / math.sqrt(D)
FASTTREE_CFG = "small_static"
SESSION_SEEDS = [98301, 98302, 98303, 98304, 98305]

SIX_CONFIGS: list[tuple[str, list[int]]] = [
    ("N32_code", [0]),
    ("N96_code", [2]),
    ("N192_code", [4]),
    ("B4_N32_het", [0, 5, 60, 120]),
    ("B4_N96_het", [2, 7, 62, 122]),
    ("B4_N192_het", [4, 9, 64, 124]),
]

CANDIDATE_BACKENDS_C1 = [
    "ours_gw_fused_v3",
    "ours_dfs_fused_v3",
    "ours_orig_qattn_fused_v3",
    "flashmask_v4_native_gpu_prep",
    "flashmask_v4_native_cpu_prep",
    "rel_spancast_cuda_mask",
    "fasttree_split",
    "binflash_split_gqa",
    "rel_sdpa_cuda_mask",
]

CANDIDATE_BACKENDS_C2 = [
    "ours_gw_fused_v3",
    "ours_dfs_fused_v3",
    "ours_orig_qattn_fused_v3",
    "flashmask_v4_native_gpu_prep",
    "rel_spancast_cuda_mask",
    "fasttree_split",
    "binflash_split_gqa",
    "rel_sdpa_cuda_mask",
]

GPU_PREP_BACKENDS = {
    "ours_gw_fused_v3",
    "ours_dfs_fused_v3",
    "ours_orig_qattn_fused_v3",
    "flashmask_v4_native_gpu_prep",
    "rel_spancast_cuda_mask",
    "rel_sdpa_cuda_mask",
}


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


def _fused_merge(o1: torch.Tensor, lse1: torch.Tensor, o2: torch.Tensor, lse2: torch.Tensor, out: torch.Tensor) -> None:
    n_pos = int(lse1.numel())
    _fused_lse_merge_kernel[(n_pos,)](lse1, lse2, o1, o2, out, n_pos, HEAD_DIM=D)


def fp64_dense_tree_attention_batched(
    q: torch.Tensor,
    kp: torch.Tensor,
    vp: torch.Tensor,
    kt: torch.Tensor,
    vt: torch.Tensor,
    parents_2d: list[list[int]],
    scale: float,
) -> torch.Tensor:
    B, N, Hq, D_ = q.shape
    Hkv = kp.shape[1]
    P = kp.shape[2]
    r = Hq // Hkv
    outs = []
    for b in range(B):
        qf = q[b].double().transpose(0, 1)
        k_all = torch.cat([kp[b], kt[b].transpose(0, 1)], dim=1).double()
        v_all = torch.cat([vp[b], vt[b].transpose(0, 1)], dim=1).double()
        k_rep = k_all.repeat_interleave(r, dim=0)
        v_rep = v_all.repeat_interleave(r, dim=0)
        mask = torch.zeros((N, P + N), dtype=torch.bool, device=q.device)
        if P > 0:
            mask[:, :P] = True
        par = parents_2d[b]
        for i in range(N):
            cur = i
            while True:
                mask[i, P + cur] = True
                if par[cur] == cur:
                    break
                cur = par[cur]
        scores = torch.matmul(qf, k_rep.transpose(-2, -1)) * scale
        scores = scores.masked_fill(~mask.unsqueeze(0), float("-inf"))
        probs = torch.softmax(scores, dim=-1)
        outs.append(torch.matmul(probs, v_rep).transpose(0, 1))
    return torch.stack(outs, dim=0)


def _load_optional_external_modules(upstream_root: Path | None) -> dict[str, Any]:
    """Load optional external baselines cleanly and record exact versions/revisions."""
    info: dict[str, Any] = {}
    if upstream_root is not None:
        sp_int = upstream_root / "Spancast" / "integrations"
        if sp_int.exists() and str(sp_int) not in sys.path:
            sys.path.insert(0, str(sp_int))
        fm_root = upstream_root / "flashmask_v4"
        if fm_root.exists() and str(fm_root) not in sys.path:
            sys.path.insert(0, str(fm_root))

    # 1. FlashMask-4 (THVFLM/FlashMask, commit 5b1d0dc)
    try:
        import cutlass
        from flashmask.frontend.torch import flashmask_attention as fm4_attn
        from flashmask.cute.ops.fwd import _flash_attn_fwd as fm4_fwd

        info["flashmask_v4"] = {
            "available": True,
            "fn": fm4_attn,
            "fwd_op": fm4_fwd,
            "repo_commit": "5b1d0dcafd2d12e1b7df665223530fcbe140c270",
            "cutlass_version": getattr(cutlass, "__version__", "unknown"),
        }
    except Exception as exc:
        info["flashmask_v4"] = {
            "available": False,
            "error": f"{type(exc).__name__}: {exc}",
        }

    # 2. FastTree (pinned 167928b5)
    try:
        from src.mlsys_fasttree_control_v2 import CONFIGS as FT_CFGS, lse_reducer, preparation, release
        from src.mlsys_fasttree_forest_control_v2 import mapped_forest

        info["fasttree"] = {
            "available": True,
            "release": release(),
            "lse_reducer": lse_reducer(),
            "preparation": preparation,
            "mapped_forest": mapped_forest,
            "configs": FT_CFGS,
            "repo_commit": "167928b56513d8ac4ae4948da70b9f6ef07d8f5f",
        }
    except Exception as exc:
        info["fasttree"] = {
            "available": False,
            "error": f"{type(exc).__name__}: {exc}",
        }

    # 3. BinFlash (pinned 24783174)
    try:
        from src.mlsys_binflash_control_v6 import derivative as bf_deriv, mask_for as bf_mask_for, release as bf_release

        info["binflash"] = {
            "available": True,
            "release": bf_release(),
            "kernel": bf_deriv(),
            "mask_for": bf_mask_for,
            "repo_commit": "247831741f7956f8963e6a0c3d179adeccbc6d20",
        }
    except Exception as exc:
        info["binflash"] = {
            "available": False,
            "error": f"{type(exc).__name__}: {exc}",
        }

    return info


def run_exp_c_session(
    *,
    session_id: int,
    out_dir: Path,
    model_path: str = "HuggingFaceTB/SmolLM3-3B",
    replay_path: Path = REPO_ROOT / ".cache/artifacts/final_confirmation/smollm3_fixed_steps.json",
    trees_path: Path = REPO_ROOT / "results/final_confirmation/independent_spec_trees.jsonl",
    upstream_root: Path | None = None,
    smoke: bool = False,
) -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    c1_jsonl = out_dir / f"exp_c1_attn_s{session_id}.jsonl"
    c2_jsonl = out_dir / f"exp_c2_verify_s{session_id}.jsonl"
    meta_json = out_dir / f"exp_c_meta_s{session_id}.json"
    for p in (c1_jsonl, c2_jsonl):
        if p.exists():
            p.unlink()

    device = torch.device("cuda")
    dtype = torch.bfloat16
    telem_pre = capture_gpu_telemetry()
    t_sess0 = time.perf_counter()

    ext = _load_optional_external_modules(upstream_root)

    # Load model and trace files
    cap = json.loads(replay_path.read_text())["steps"]
    sel_steps = [cap[i] for i in range(0, len(cap), 3)]
    assert len(sel_steps) == 30
    trees_by_id = {
        r["tree_id"]: r
        for r in (json.loads(l) for l in trees_path.read_text().splitlines() if l.strip())
    }

    tokenizer = AutoTokenizer.from_pretrained(model_path, local_files_only=True)
    nl_ids = tokenizer.encode("\n\n", add_special_tokens=False) or [198]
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
    eps = float(cfg.rms_norm_eps)
    assert (L, hq, hkv, d) == (L_ATTN, HQ, HKV, D)

    layers = hf_model.model.layers
    embed = hf_model.model.embed_tokens
    final_norm = hf_model.model.norm
    lm_head = hf_model.lm_head

    ws = MetaWorkspace(device)
    e0 = torch.cuda.Event(enable_timing=True)
    e1 = torch.cuda.Event(enable_timing=True)
    ev_a0 = [torch.cuda.Event(enable_timing=True) for _ in range(L)]
    ev_a1 = [torch.cuda.Event(enable_timing=True) for _ in range(L)]

    def _time_event_blocks(fn, *, warmup: int = 3, n_blocks: int = 5, min_reps: int = 2, max_reps: int = 40, target_ms: float = 8.0) -> float:
        for _ in range(warmup):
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

    def _time_host_wall_us(fn, *, warmup: int = 2, reps: int = 11) -> float:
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

    # Build 4 distinct real 512-token SmolLM3-3B prefixes for model-derived C1 layers
    prefix_pool_4: list[list[int]] = []
    for b_idx in range(4):
        toks: list[int] = []
        k = b_idx * 5
        while len(toks) < P_ATTN:
            toks.extend(sel_steps[k % len(sel_steps)]["prefix_tokens"])
            toks.extend(nl_ids)
            k += 1
        prefix_pool_4.append(toks[:P_ATTN])

    @torch.no_grad()
    def capture_model_derived_c1(parents_2d: list[list[int]], depths_2d: list[list[int]]) -> dict[str, Any]:
        """Capture genuine 36-layer post-RoPE SmolLM3-3B (Q, K_pref, V_pref, K_tree, V_tree) for B in {1, 4}."""
        B = len(parents_2d)
        N = len(parents_2d[0])
        qs_b = [[] for _ in range(L)]
        kps_b = [[] for _ in range(L)]
        vps_b = [[] for _ in range(L)]
        kts_b = [[] for _ in range(L)]
        vts_b = [[] for _ in range(L)]
        for b in range(B):
            pref_ids = prefix_pool_4[b]
            # 1. Prefill P=512
            inp_p = torch.tensor(pref_ids, device=device, dtype=torch.long)
            pos_p = torch.arange(P_ATTN, device=device, dtype=torch.long)
            cos_p, sin_p = hf_model.model.rotary_emb(
                torch.empty((1, P_ATTN, cfg.hidden_size), device=device, dtype=dtype), pos_p.unsqueeze(0)
            )
            cos_p, sin_p = cos_p.squeeze(0), sin_p.squeeze(0)
            k_p_layers, v_p_layers = [], []
            h = embed(inp_p)
            for li, lyr in enumerate(layers):
                u = F.rms_norm(h, (cfg.hidden_size,), lyr.input_layernorm.weight, eps)
                at = lyr.self_attn
                q = at.q_proj(u).view(P_ATTN, hq, d)
                k = at.k_proj(u).view(P_ATTN, hkv, d)
                v = at.v_proj(u).view(P_ATTN, hkv, d)
                q, k = _apply_rope_ll(q, k, cos_p, sin_p)
                kp_l = k.transpose(0, 1).contiguous()
                vp_l = v.transpose(0, 1).contiguous()
                k_p_layers.append(kp_l)
                v_p_layers.append(vp_l)
                ao = F.scaled_dot_product_attention(
                    q.transpose(0, 1).unsqueeze(0), kp_l.unsqueeze(0), vp_l.unsqueeze(0),
                    is_causal=True, enable_gqa=True,
                ).squeeze(0).transpose(0, 1)
                h = h + at.o_proj(ao.contiguous().view(P_ATTN, hq * d))
                u2 = F.rms_norm(h, (cfg.hidden_size,), lyr.post_attention_layernorm.weight, eps)
                ml = lyr.mlp
                h = h + ml.down_proj(F.silu(ml.gate_proj(u2)) * ml.up_proj(u2))

            # 2. Forward tree tokens of length N with RoPE positions P_ATTN + depth
            src_toks = list(sel_steps[(b * 3) % len(sel_steps)]["tree_tokens_dfs"])
            while len(src_toks) < N:
                src_toks.extend(sel_steps[(b * 3 + 1) % len(sel_steps)]["tree_tokens_dfs"])
            inp_t = torch.tensor(src_toks[:N], device=device, dtype=torch.long)
            pos_t = torch.tensor([P_ATTN + dp for dp in depths_2d[b]], device=device, dtype=torch.long)
            cos_t, sin_t = hf_model.model.rotary_emb(
                torch.empty((1, N, cfg.hidden_size), device=device, dtype=dtype), pos_t.unsqueeze(0)
            )
            cos_t, sin_t = cos_t.squeeze(0), sin_t.squeeze(0)
            par_1 = torch.tensor([parents_2d[b]], device=device, dtype=torch.int32)
            sdpa_m = build_sdpa_mask_cuda(par_1, P_ATTN, ws=ws)
            h = embed(inp_t)
            for li, lyr in enumerate(layers):
                u = F.rms_norm(h, (cfg.hidden_size,), lyr.input_layernorm.weight, eps)
                at = lyr.self_attn
                q = at.q_proj(u).view(N, hq, d)
                k = at.k_proj(u).view(N, hkv, d)
                v = at.v_proj(u).view(N, hkv, d)
                q, k = _apply_rope_ll(q, k, cos_t, sin_t)
                qs_b[li].append(q.contiguous())
                kts_b[li].append(k.contiguous())
                vts_b[li].append(v.contiguous())
                kps_b[li].append(k_p_layers[li])
                vps_b[li].append(v_p_layers[li])
                k_all = torch.cat([k_p_layers[li], k.transpose(0, 1)], dim=1).unsqueeze(0)
                v_all = torch.cat([v_p_layers[li], v.transpose(0, 1)], dim=1).unsqueeze(0)
                ao = F.scaled_dot_product_attention(
                    q.transpose(0, 1).unsqueeze(0), k_all, v_all, attn_mask=sdpa_m, enable_gqa=True,
                ).squeeze(0).transpose(0, 1)
                h = h + at.o_proj(ao.contiguous().view(N, hq * d))
                u2 = F.rms_norm(h, (cfg.hidden_size,), lyr.post_attention_layernorm.weight, eps)
                ml = lyr.mlp
                h = h + ml.down_proj(F.silu(ml.gate_proj(u2)) * ml.up_proj(u2))
        return {
            "qs": [torch.stack(qs_b[li], dim=0).contiguous() for li in range(L)],
            "kps": [torch.stack(kps_b[li], dim=0).contiguous() for li in range(L)],
            "vps": [torch.stack(vps_b[li], dim=0).contiguous() for li in range(L)],
            "kts": [torch.stack(kts_b[li], dim=0).contiguous() for li in range(L)],
            "vts": [torch.stack(vts_b[li], dim=0).contiguous() for li in range(L)],
        }

    def _prep_fasttree(parents_2d: list[list[int]]) -> dict[str, Any]:
        ft = ext["fasttree"]
        B = len(parents_2d)
        N = len(parents_2d[0])
        if B == 1:
            m = ft["preparation"](parents_2d[0], HQ, HKV, D, setting=FASTTREE_CFG, device="cuda")
            return {"is_forest": False, "m": m, "n_tot": N}
        cfg_ft = ft["configs"][FASTTREE_CFG]
        nodes, pointers = ft["mapped_forest"](parents_2d)
        ft_mod = ft["release"]
        params = ft_mod.FastTreeParams()
        params.set_values(0.66, 0.33, 0.1)
        params.set_q_tile_sizes(list(cfg_ft["q_tiles"]))
        params.set_kv_tile_sizes(list(cfg_ft["kv_tiles"]))
        params.set_kv_group_num(HQ // HKV)
        with redirect_stdout(io.StringIO()):
            aux, _ = ft_mod.fasttree_preparation(
                nodes, pointers, B * N, HQ, HKV, D, [1024, 128],
                list(cfg_ft["threshold1"]), list(cfg_ft["threshold2"]), params,
            )
        aux = list(aux)
        extra = max(0, max(params.TSKs) - 1 - 32)
        if extra:
            aux[0] = torch.cat((aux[0], torch.full((extra,), -1, device=aux[0].device, dtype=torch.int32)))
        m = SimpleNamespace(aux=aux, q_tiles=list(params.TSQs), kv_tiles=list(params.TSKs))
        return {"is_forest": True, "m": m, "n_tot": B * N}

    def _prep_binflash(parents_2d: list[list[int]]) -> dict[str, Any]:
        bf = ext["binflash"]
        mod = bf["release"]
        B = len(parents_2d)
        N = len(parents_2d[0])
        padded = triton.cdiv(N, 128) * 128
        metas = []
        for b in range(B):
            mask = bf["mask_for"](parents_2d[b], padded, device)
            ci, nf, nt, mp, bm, bn, packed = mod._dispatch_and_preprocess(mask, D)
            metas.append((mask, mp, ci, nf, nt, bm, bn, packed))
        return {"padded": padded, "metas": metas}

    def _build_c1_runner(
        bk: str,
        parents_2d: list[list[int]],
        par_t: torch.Tensor,
        dep_t: torch.Tensor,
        pl_t: torch.Tensor,
        cu_t: torch.Tensor,
        fm_ws: TorchFlashMaskWorkspace,
        tens: dict[str, list[torch.Tensor]],
        bufs: dict[str, Any],
    ):
        B, N = par_t.shape
        qs, kps, vps, kts, vts = tens["qs"], tens["kps"], tens["vps"], tens["kts"], tens["vts"]
        out_buf = bufs["out_buf"]
        o1_buf, lse1_buf = bufs["o1_buf"], bufs["lse1_buf"]
        o2_buf, lse2_buf = bufs["o2_buf"], bufs["lse2_buf"]
        lse1_sc_buf = bufs["lse1_sc_buf"]
        k_hnd, v_hnd = bufs["k_hnd"], bufs["v_hnd"]
        k_nhd, v_nhd = bufs["k_nhd"], bufs["v_nhd"]
        kv_paged, kv_p5, bt, b_idx, blks_w, inbs_w = bufs["spancast"]
        bf_pq, bf_pk, bf_pv, bf_o, bf_lse = bufs["binflash"]

        if bk == "ours_orig_qattn_fused_v3":
            def prep():
                return build_orig_qattn_meta_dfs_cuda(par_t, dep_t, bq=16, gh=4, cap=128, ws=ws)
            def run_l(mm, n_layers=L_ATTN):
                keys, bits, lens, _ = mm
                for li in range(n_layers):
                    orig_qattn_v3(qs[li], kps[li], vps[li], kts[li], vts[li], keys, bits, lens, out_buf, SCALE, fused_prefix=True, gh=4, pref_lens=pl_t)
                return out_buf
        elif bk == "ours_gw_fused_v3":
            def prep():
                return par_t
            def run_l(mm, n_layers=L_ATTN):
                for li in range(n_layers):
                    grouped_walk_v3(qs[li], kps[li], vps[li], kts[li], vts[li], mm, out_buf, SCALE, fused_prefix=True, max_depth=128, pref_lens=pl_t)
                return out_buf
        elif bk == "ours_dfs_fused_v3":
            def prep():
                return build_anc_table_cuda(par_t, dep_t, bq=16, max_anc=128, ws=ws)
            def run_l(mm, n_layers=L_ATTN):
                for li in range(n_layers):
                    dfs_compact_v3(qs[li], kps[li], vps[li], kts[li], vts[li], dep_t, mm, out_buf, SCALE, fused_prefix=True, gh=4, pref_lens=pl_t)
                return out_buf
        elif bk == "rel_sdpa_cuda_mask":
            def prep():
                return build_sdpa_mask_cuda(par_t, P_ATTN, ws=ws)
            def run_l(mm, n_layers=L_ATTN):
                for li in range(n_layers):
                    k_hnd[li][:, :, P_ATTN:].copy_(kts[li].transpose(1, 2))
                    v_hnd[li][:, :, P_ATTN:].copy_(vts[li].transpose(1, 2))
                    o = F.scaled_dot_product_attention(qs[li].transpose(1, 2), k_hnd[li], v_hnd[li], attn_mask=mm, enable_gqa=True)
                    out_buf.copy_(o.transpose(1, 2))
                return out_buf
        elif bk == "rel_spancast_cuda_mask":
            def prep():
                return build_spancast_bitmask_cuda(par_t, ws=ws).view(B * N, -1)
            def run_l(mm, n_layers=L_ATTN):
                for li in range(n_layers):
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
                return out_buf
        elif bk in ("flashmask_v4_native_gpu_prep", "flashmask_v4_native_cpu_prep"):
            fm4_fn = ext["flashmask_v4"]["fn"]
            if bk == "flashmask_v4_native_gpu_prep":
                def prep():
                    return build_flashmask_2ch_cuda_torch(dep_t, P_ATTN, ws=fm_ws)
            else:
                def prep():
                    return build_flashmask_2ch_cpu_torch(parents_2d, P_ATTN, device)
            def run_l(mm, n_layers=L_ATTN):
                o = None
                for li in range(n_layers):
                    k_nhd[li][:, P_ATTN:].copy_(kts[li])
                    v_nhd[li][:, P_ATTN:].copy_(vts[li])
                    o = fm4_fn(qs[li], k_nhd[li], v_nhd[li], mm, causal=False, softmax_scale=SCALE, return_lse=False)
                return o
        elif bk == "fasttree_split":
            ft_mod = ext["fasttree"]["release"]
            ft_red = ext["fasttree"]["lse_reducer"]
            def prep():
                return _prep_fasttree(parents_2d)
            def run_l(mm, n_layers=L_ATTN):
                mo = mm["m"]
                aux = mo.aux
                mid_o, mid_lse = aux[9:11]
                ntot = mm["n_tot"]
                for li in range(n_layers):
                    prefix_lse_v3(qs[li], kps[li], vps[li], o1_buf, lse1_buf, SCALE, bq=16, bk=64, pref_lens=pl_t)
                    qi = qs[li].view(ntot, HQ, D)
                    ki = kts[li].view(ntot, HKV, D)
                    vi = vts[li].view(ntot, HKV, D)
                    o2_f = o2_buf.view(ntot, HQ, D)
                    l2_f = lse2_buf.view(ntot, HQ)
                    ft_mod._fasttree_decode_stage1(qi, ki, vi, *aux[:6], SCALE, mid_o, mid_lse, aux[11], aux[12], HQ, D, HKV, mo.q_tiles, mo.kv_tiles)
                    ft_red[(ntot, HQ)](*aux[6:9], mid_o, mid_lse, o2_f, l2_f, l2_f.stride(0), mid_o.stride(0), mid_o.stride(1), mid_lse.stride(0), o2_f.stride(0), o2_f.stride(1), D, 4)
                    _fused_merge(o1_buf, lse1_buf, o2_buf, lse2_buf, out_buf)
                return out_buf
        elif bk == "binflash_split_gqa":
            bf_kern = ext["binflash"]["kernel"]
            def prep():
                return _prep_binflash(parents_2d)
            def run_l(mm, n_layers=L_ATTN):
                metas = mm["metas"]
                pad = mm["padded"]
                for li in range(n_layers):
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
                return out_buf
        else:
            raise ValueError(bk)
        return prep, run_l

    def _alloc_c1_bufs(B: int, N: int, tens: dict[str, list[torch.Tensor]]) -> dict[str, Any]:
        kps, vps = tens["kps"], tens["vps"]
        k_hnd = [torch.empty((B, HKV, P_ATTN + N, D), device=device, dtype=dtype) for _ in range(L_ATTN)]
        v_hnd = [torch.empty((B, HKV, P_ATTN + N, D), device=device, dtype=dtype) for _ in range(L_ATTN)]
        k_nhd = [torch.empty((B, P_ATTN + N, HKV, D), device=device, dtype=dtype) for _ in range(L_ATTN)]
        v_nhd = [torch.empty((B, P_ATTN + N, HKV, D), device=device, dtype=dtype) for _ in range(L_ATTN)]
        for li in range(L_ATTN):
            k_hnd[li][:, :, :P_ATTN].copy_(kps[li])
            v_hnd[li][:, :, :P_ATTN].copy_(vps[li])
            k_nhd[li][:, :P_ATTN].copy_(kps[li].transpose(1, 2))
            v_nhd[li][:, :P_ATTN].copy_(vps[li].transpose(1, 2))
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
        return {
            "out_buf": torch.empty((B, N, HQ, D), device=device, dtype=dtype),
            "o1_buf": torch.empty((B, N, HQ, D), device=device, dtype=dtype),
            "lse1_buf": torch.empty((B, N, HQ), device=device, dtype=torch.float32),
            "o2_buf": torch.empty((B, N, HQ, D), device=device, dtype=dtype),
            "lse2_buf": torch.empty((B, N, HQ), device=device, dtype=torch.float32),
            "lse1_sc_buf": torch.empty((HQ, B * N), device=device, dtype=torch.float32),
            "k_hnd": k_hnd, "v_hnd": v_hnd, "k_nhd": k_nhd, "v_nhd": v_nhd,
            "spancast": (kv_paged, kv_p5, bt, b_idx, blks_w, inbs_w),
            "binflash": (
                torch.zeros((1, HQ, padded, D), device=device, dtype=dtype),
                torch.zeros((1, HKV, padded, D), device=device, dtype=dtype),
                torch.zeros((1, HKV, padded, D), device=device, dtype=dtype),
                torch.empty((1, HQ, padded, D), device=device, dtype=dtype),
                torch.empty((1, HQ, padded), device=device, dtype=torch.float32),
            ),
        }

    # Pre-check external baseline compatibility & FP64 correctness
    compat_matrix: dict[str, dict[str, Any]] = {}
    active_c1: list[str] = []
    # Use N32_code and B4_N96_het for gate
    gate_cfgs = [("N32_code", [0]), ("B4_N96_het", [2, 7, 62, 122])] if not smoke else [("N32_code", [0])]
    gate_data = []
    for glbl, gtids in gate_cfgs:
        gp, _ = _pad_het_parents([trees_by_id[tid] for tid in gtids])
        gd = _compute_depths(gp)
        gtens = capture_model_derived_c1(gp, gd)
        gbufs = _alloc_c1_bufs(len(gp), len(gp[0]), gtens)
        gref = fp64_dense_tree_attention_batched(
            gtens["qs"][0], gtens["kps"][0], gtens["vps"][0], gtens["kts"][0], gtens["vts"][0], gp, SCALE
        )
        gate_data.append((glbl, gp, gd, gtens, gbufs, gref))

    for bk in CANDIDATE_BACKENDS_C1:
        if bk.startswith("flashmask_v4") and not ext["flashmask_v4"]["available"]:
            compat_matrix[bk] = {"compatible": False, "stage": "import", "error": ext["flashmask_v4"]["error"]}
            continue
        if bk == "fasttree_split" and not ext["fasttree"]["available"]:
            compat_matrix[bk] = {"compatible": False, "stage": "import", "error": ext["fasttree"]["error"]}
            continue
        if bk == "binflash_split_gqa" and not ext["binflash"]["available"]:
            compat_matrix[bk] = {"compatible": False, "stage": "import", "error": ext["binflash"]["error"]}
            continue
        try:
            checks = []
            max_abs_all = 0.0
            max_rel_l2_all = 0.0
            for glbl, gp, gd, gtens, gbufs, gref in gate_data:
                B, N = len(gp), len(gp[0])
                par_t = torch.tensor(gp, device=device, dtype=torch.int32)
                dep_t = torch.tensor(gd, device=device, dtype=torch.int32)
                pl_t = torch.full((B,), P_ATTN, device=device, dtype=torch.int32)
                cu_t = torch.arange(0, (B + 1) * N, N, device=device, dtype=torch.int32)
                fm_ws = TorchFlashMaskWorkspace(B, P_ATTN + N, N, device=device)
                prep, run_l = _build_c1_runner(bk, gp, par_t, dep_t, pl_t, cu_t, fm_ws, gtens, gbufs)
                mm = prep()
                if bk == "flashmask_v4_native_gpu_prep":
                    cpu_idx = build_flashmask_2ch_cpu_torch(gp, P_ATTN, device)
                    idx_diff = int((mm - cpu_idx).abs().max().item())
                    assert idx_diff == 0, f"GPU vs CPU FlashMask index mismatch: {idx_diff}"
                out0 = run_l(mm, n_layers=1)
                torch.cuda.synchronize()
                diff = (out0.double() - gref).abs()
                mabs = float(diff.max().item())
                rl2 = float(torch.linalg.norm(diff).item() / max(float(torch.linalg.norm(gref).item()), 1e-12))
                max_abs_all = max(max_abs_all, mabs)
                max_rel_l2_all = max(max_rel_l2_all, rl2)
                checks.append({"config": glbl, "max_abs_vs_fp64": round(mabs, 6), "rel_l2_vs_fp64": round(rl2, 6)})
                assert mabs <= 0.05 and rl2 <= 0.015, f"FP64 tolerance exceeded for {bk} on {glbl}: max_abs={mabs}, rel_l2={rl2}"
            extra_meta: dict[str, Any] = {}
            if bk.startswith("flashmask_v4"):
                cc = torch.cuda.get_device_capability(0)[0]
                fwd_op = ext["flashmask_v4"]["fwd_op"]
                extra_meta = {
                    "repo_commit": ext["flashmask_v4"]["repo_commit"],
                    "cutlass_version": ext["flashmask_v4"]["cutlass_version"],
                    "dispatched_kernel_class": "FlashAttentionForwardSm100" if cc == 10 else ("FlashAttentionForwardSm90" if cc == 9 else f"SM{cc}x"),
                    "compile_cache_keys": [str(k) for k in list(fwd_op.compile_cache.keys())[:4]],
                }
            elif bk == "fasttree_split":
                extra_meta = {"repo_commit": ext["fasttree"]["repo_commit"]}
            elif bk == "binflash_split_gqa":
                extra_meta = {"repo_commit": ext["binflash"]["repo_commit"]}
            compat_matrix[bk] = {
                "compatible": True,
                "max_abs_vs_fp64": round(max_abs_all, 6),
                "max_rel_l2_vs_fp64": round(max_rel_l2_all, 6),
                "checks": checks,
                **extra_meta,
            }
            active_c1.append(bk)
            print(f"[exp_c s{session_id} GATE PASS] {bk}: max_abs={max_abs_all:.6f}, rel_l2={max_rel_l2_all:.6f}", flush=True)
        except Exception as exc:
            torch.cuda.synchronize()
            compat_matrix[bk] = {
                "compatible": False,
                "stage": "runtime_or_correctness",
                "error": f"{type(exc).__name__}: {exc}",
                "traceback_tail": traceback.format_exc().splitlines()[-6:],
            }
            print(f"[exp_c s{session_id} GATE SKIP] {bk}: {type(exc).__name__}: {exc}", flush=True)

    del gate_data
    torch.cuda.empty_cache()

    rng = np.random.default_rng(SESSION_SEEDS[session_id])

    # ======================== PART C1: 6 configs x 36 model-derived layers ========================
    cfg_list = SIX_CONFIGS[:2] if smoke else SIX_CONFIGS
    print(f"[exp_c s{session_id}] Part C1: {len(cfg_list)} configs x {len(active_c1)} active backends...", flush=True)
    for lbl, tids in cfg_list:
        parents_2d, real_ns = _pad_het_parents([trees_by_id[tid] for tid in tids])
        depths_2d = _compute_depths(parents_2d)
        B, N = len(parents_2d), len(parents_2d[0])
        par_t = torch.tensor(parents_2d, device=device, dtype=torch.int32)
        dep_t = torch.tensor(depths_2d, device=device, dtype=torch.int32)
        pl_t = torch.full((B,), P_ATTN, device=device, dtype=torch.int32)
        cu_t = torch.arange(0, (B + 1) * N, N, device=device, dtype=torch.int32)
        fm_ws = TorchFlashMaskWorkspace(B, P_ATTN + N, N, device=device)

        tens = capture_model_derived_c1(parents_2d, depths_2d)
        bufs = _alloc_c1_bufs(B, N, tens)

        order = list(active_c1)
        rng.shuffle(order)
        row_res: dict[str, Any] = {}
        for bk in order:
            try:
                prep, run_l = _build_c1_runner(bk, parents_2d, par_t, dep_t, pl_t, cu_t, fm_ws, tens, bufs)
                m = prep()
                hw_reps = 7 if bk == "fasttree_split" else 11
                if bk == "ours_gw_fused_v3":
                    prep_ev, prep_hw = 0.0, 0.0
                elif bk in GPU_PREP_BACKENDS:
                    prep_ev = _time_event_blocks(prep, warmup=3, n_blocks=5, min_reps=15, max_reps=80, target_ms=3.0)
                    prep_hw = _time_host_wall_us(prep, warmup=2, reps=hw_reps)
                else:
                    prep_ev = None
                    prep_hw = _time_host_wall_us(prep, warmup=2, reps=hw_reps)
                exec_ev = _time_event_blocks(lambda: run_l(m), warmup=3, n_blocks=5, min_reps=2, max_reps=30, target_ms=8.0)
                exec_hw = _time_host_wall_us(lambda: run_l(m), warmup=2, reps=hw_reps)
                tot_ev = _time_event_blocks(lambda: run_l(prep()), warmup=3, n_blocks=5, min_reps=2, max_reps=30, target_ms=8.0) if bk in GPU_PREP_BACKENDS else None
                tot_hw = _time_host_wall_us(lambda: run_l(prep()), warmup=2, reps=hw_reps)
                row_res[bk] = {
                    "ok": True,
                    "prep_event_us": round(prep_ev, 2) if prep_ev is not None else None,
                    "prep_host_us": round(prep_hw, 2),
                    "exec_36l_event_us": round(exec_ev, 2),
                    "exec_36l_host_us": round(exec_hw, 2),
                    "total_36l_event_us": round(tot_ev, 2) if tot_ev is not None else None,
                    "total_36l_host_us": round(tot_hw, 2),
                }
            except Exception as exc:
                torch.cuda.synchronize()
                row_res[bk] = {"ok": False, "error": f"{type(exc).__name__}: {exc}"}
        append_jsonl(c1_jsonl, {
            "session_id": session_id, "label": lbl, "B": B, "N": N, "P": P_ATTN,
            "real_ns": real_ns, "order": order, "results": row_res,
        })
        del tens, bufs
        torch.cuda.empty_cache()

    # ======================== PART C2: 30 naturally captured SmolLM3-3B steps ========================
    active_c2 = [bk for bk in CANDIDATE_BACKENDS_C2 if bk in active_c1]
    step_list = sel_steps[:3] if smoke else sel_steps
    print(f"[exp_c s{session_id}] Part C2: {len(step_list)} natural SmolLM3-3B steps x {len(active_c2)} active backends...", flush=True)

    MAX_NAT_SEQ = 320
    k_cont_hnd = [torch.empty((1, hkv, MAX_NAT_SEQ, d), device=device, dtype=dtype) for _ in range(L)]
    v_cont_hnd = [torch.empty((1, hkv, MAX_NAT_SEQ, d), device=device, dtype=dtype) for _ in range(L)]
    k_cont_nhd = [torch.empty((1, MAX_NAT_SEQ, hkv, d), device=device, dtype=dtype) for _ in range(L)]
    v_cont_nhd = [torch.empty((1, MAX_NAT_SEQ, hkv, d), device=device, dtype=dtype) for _ in range(L)]
    o_buf = torch.empty((1, 128, hq, d), device=device, dtype=dtype)
    o1_buf = torch.empty((1, 128, hq, d), device=device, dtype=dtype)
    lse1_buf = torch.empty((1, 128, hq), device=device, dtype=torch.float32)
    o2_buf = torch.empty((1, 128, hq, d), device=device, dtype=dtype)
    lse2_buf = torch.empty((1, 128, hq), device=device, dtype=torch.float32)
    lse1_sc_buf = torch.empty((hq, 128), device=device, dtype=torch.float32)
    fm_ws_c2 = TorchFlashMaskWorkspace(1, MAX_NAT_SEQ, 128, device=device)

    bs = 16
    max_bpr = math.ceil((MAX_NAT_SEQ + 32) / bs)
    bt_c2 = torch.arange(max_bpr, device=device, dtype=torch.int32).view(1, max_bpr).contiguous()
    kv_paged_c2 = torch.zeros((max_bpr, hkv, bs, 2 * d), device=device, dtype=dtype)
    bf_pq_c2 = torch.zeros((1, hq, 128, d), device=device, dtype=dtype)
    bf_pk_c2 = torch.zeros((1, hkv, 128, d), device=device, dtype=dtype)
    bf_pv_c2 = torch.zeros((1, hkv, 128, d), device=device, dtype=dtype)
    bf_o_c2 = torch.empty_like(bf_pq_c2)
    bf_lse_c2 = torch.empty((1, hq, 128), device=device, dtype=torch.float32)

    @torch.no_grad()
    def prefill_c2(pref_ids: list[int]) -> int:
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
            k_cont_hnd[li][0, :, :P, :].copy_(k.transpose(0, 1))
            v_cont_hnd[li][0, :, :P, :].copy_(v.transpose(0, 1))
            k_cont_nhd[li][0, :P, :, :].copy_(k)
            v_cont_nhd[li][0, :P, :, :].copy_(v)
            ao = F.scaled_dot_product_attention(
                q.transpose(0, 1).unsqueeze(0), k_cont_hnd[li][:, :, :P], v_cont_hnd[li][:, :, :P],
                is_causal=True, enable_gqa=True,
            ).squeeze(0).transpose(0, 1)
            h = h + at.o_proj(ao.contiguous().view(P, hq * d))
            u2 = F.rms_norm(h, (cfg.hidden_size,), lyr.post_attention_layernorm.weight, eps)
            ml = lyr.mlp
            h = h + ml.down_proj(F.silu(ml.gate_proj(u2)) * ml.up_proj(u2))
        return P

    def prep_c2(bk: str, pa: list[int], par_t: torch.Tensor, dep_t: torch.Tensor, P: int) -> Any:
        if bk == "ours_gw_fused_v3":
            return par_t
        if bk == "ours_dfs_fused_v3":
            return build_anc_table_cuda(par_t, dep_t, bq=16, max_anc=128, ws=ws)
        if bk == "ours_orig_qattn_fused_v3":
            return build_orig_qattn_meta_dfs_cuda(par_t, dep_t, bq=16, gh=4, cap=128, ws=ws)
        if bk == "rel_sdpa_cuda_mask":
            return build_sdpa_mask_cuda(par_t, P, ws=ws)
        if bk == "rel_spancast_cuda_mask":
            return build_spancast_bitmask_cuda(par_t, ws=ws).view(len(pa), -1)
        if bk == "flashmask_v4_native_gpu_prep":
            return build_flashmask_2ch_cuda_torch(dep_t, P, ws=fm_ws_c2)
        if bk == "fasttree_split":
            return _prep_fasttree([pa])
        if bk == "binflash_split_gqa":
            return _prep_binflash([pa])
        raise ValueError(bk)

    @torch.no_grad()
    def run_verify_c2(
        bk: str, mm: Any, inp: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor,
        par_t: torch.Tensor, dep_t: torch.Tensor, pl_t: torch.Tensor, cu_t: torch.Tensor,
        P: int, n: int, blks_w: torch.Tensor, inbs_w: torch.Tensor,
        *, record_attn_events: bool = False, return_preds: bool = False,
    ) -> list[int] | None:
        out_s = o_buf[:, :n]
        o1_s, lse1_s = o1_buf[:, :n], lse1_buf[:, :n]
        o2_s, lse2_s = o2_buf[:, :n], lse2_buf[:, :n]
        lse1_sc = lse1_sc_buf[:, :n]
        h = embed(inp)
        for li, lyr in enumerate(layers):
            u = F.rms_norm(h, (cfg.hidden_size,), lyr.input_layernorm.weight, eps)
            at = lyr.self_attn
            q = at.q_proj(u).view(n, hq, d)
            k = at.k_proj(u).view(n, hkv, d)
            v = at.v_proj(u).view(n, hkv, d)
            q, k = _apply_rope_ll(q, k, cos, sin)
            q4, k4, v4 = q.contiguous().unsqueeze(0), k.contiguous().unsqueeze(0), v.contiguous().unsqueeze(0)
            if record_attn_events:
                ev_a0[li].record()
            if bk == "ours_gw_fused_v3":
                grouped_walk_v3(q4, k_cont_hnd[li][:, :, :P], v_cont_hnd[li][:, :, :P], k4, v4, mm, out_s, SCALE, fused_prefix=True, max_depth=128, pref_lens=pl_t)
                ao = out_s[0]
            elif bk == "ours_dfs_fused_v3":
                dfs_compact_v3(q4, k_cont_hnd[li][:, :, :P], v_cont_hnd[li][:, :, :P], k4, v4, dep_t, mm, out_s, SCALE, fused_prefix=True, gh=4, pref_lens=pl_t)
                ao = out_s[0]
            elif bk == "ours_orig_qattn_fused_v3":
                keys, bits, lens, _ = mm
                orig_qattn_v3(q4, k_cont_hnd[li][:, :, :P], v_cont_hnd[li][:, :, :P], k4, v4, keys, bits, lens, out_s, SCALE, fused_prefix=True, gh=4, pref_lens=pl_t)
                ao = out_s[0]
            elif bk == "rel_sdpa_cuda_mask":
                k_cont_hnd[li][0, :, P : P + n].copy_(k.transpose(0, 1))
                v_cont_hnd[li][0, :, P : P + n].copy_(v.transpose(0, 1))
                ao = F.scaled_dot_product_attention(
                    q.transpose(0, 1).unsqueeze(0), k_cont_hnd[li][:, :, : P + n], v_cont_hnd[li][:, :, : P + n],
                    attn_mask=mm, enable_gqa=True,
                ).squeeze(0).transpose(0, 1)
            elif bk == "rel_spancast_cuda_mask":
                prefix_lse_v3(q4, k_cont_hnd[li][:, :, :P], v_cont_hnd[li][:, :, :P], o1_s, lse1_s, SCALE, bq=16, bk=64, pref_lens=pl_t)
                kv_paged_c2[blks_w, :, inbs_w, :d] = k
                kv_paged_c2[blks_w, :, inbs_w, d:] = v
                lse1_sc.copy_(lse1_s[0].transpose(0, 1))
                spancast_dense_tree_part(q, kv_paged_c2, bt_c2, mm, cu_t, pl_t, out_s[0], SCALE, n, o1=o1_s[0], lse1=lse1_sc, bq=16, bk=32, max_gs=4)
                ao = out_s[0]
            elif bk == "flashmask_v4_native_gpu_prep":
                k_cont_nhd[li][0, P : P + n].copy_(k)
                v_cont_nhd[li][0, P : P + n].copy_(v)
                ao = ext["flashmask_v4"]["fn"](
                    q4, k_cont_nhd[li][:, : P + n], v_cont_nhd[li][:, : P + n], mm,
                    causal=False, softmax_scale=SCALE, return_lse=False,
                )[0]
            elif bk == "fasttree_split":
                ft_mod = ext["fasttree"]["release"]
                ft_red = ext["fasttree"]["lse_reducer"]
                mo = mm["m"]
                aux = mo.aux
                mid_o, mid_lse = aux[9:11]
                prefix_lse_v3(q4, k_cont_hnd[li][:, :, :P], v_cont_hnd[li][:, :, :P], o1_s, lse1_s, SCALE, bq=16, bk=64, pref_lens=pl_t)
                ft_mod._fasttree_decode_stage1(q, k, v, *aux[:6], SCALE, mid_o, mid_lse, aux[11], aux[12], hq, d, hkv, mo.q_tiles, mo.kv_tiles)
                ft_red[(n, hq)](*aux[6:9], mid_o, mid_lse, o2_s[0], lse2_s[0], lse2_s[0].stride(0), mid_o.stride(0), mid_o.stride(1), mid_lse.stride(0), o2_s[0].stride(0), o2_s[0].stride(1), d, 4)
                _fused_merge(o1_s, lse1_s, o2_s, lse2_s, out_s)
                ao = out_s[0]
            elif bk == "binflash_split_gqa":
                bf_kern = ext["binflash"]["kernel"]
                mask_b, mp_b, ci_b, nf_b, nt_b, bm_b, bn_b, pk_b = mm["metas"][0]
                prefix_lse_v3(q4, k_cont_hnd[li][:, :, :P], v_cont_hnd[li][:, :, :P], o1_s, lse1_s, SCALE, bq=16, bk=64, pref_lens=pl_t)
                bf_pq_c2[0, :, :n, :].copy_(q.transpose(0, 1))
                bf_pk_c2[0, :, :n, :].copy_(k.transpose(0, 1))
                bf_pv_c2[0, :, :n, :].copy_(v.transpose(0, 1))
                bf_kern[(triton.cdiv(n, bm_b), hq)](
                    bf_pq_c2, bf_pk_c2, bf_pv_c2, SCALE, bf_o_c2, mask_b, mp_b, ci_b, nf_b, nt_b, bf_lse_c2, 0.0,
                    *bf_pq_c2.stride(), bf_pk_c2.stride(2), bf_pk_c2.stride(3), bf_pv_c2.stride(2), bf_pv_c2.stride(3),
                    bf_o_c2.stride(2), bf_o_c2.stride(3), *mask_b.stride(), *mp_b.stride(), ci_b.stride(0),
                    hq, hq // hkv, 128, hq,
                    HEAD_DIM=d, BLOCK_M=bm_b, BLOCK_N=bn_b, USE_PACKED=pk_b,
                    PRECISE=True, APPROX_SOFTMAX=False, num_warps=4, num_stages=1,
                )
                o2_s[0].copy_(bf_o_c2[0, :, :n, :].transpose(0, 1))
                lse2_s[0].copy_(bf_lse_c2[0, :, :n].transpose(0, 1))
                _fused_merge(o1_s, lse1_s, o2_s, lse2_s, out_s)
                ao = out_s[0]
            if record_attn_events:
                ev_a1[li].record()
            h = h + at.o_proj(ao.contiguous().view(n, hq * d))
            u2 = F.rms_norm(h, (cfg.hidden_size,), lyr.post_attention_layernorm.weight, eps)
            ml = lyr.mlp
            h = h + ml.down_proj(F.silu(ml.gate_proj(u2)) * ml.up_proj(u2))
        logits = lm_head(F.rms_norm(h, (cfg.hidden_size,), final_norm.weight, eps))
        return logits.argmax(dim=-1).tolist() if return_preds else None

    for s_idx, st in enumerate(step_list):
        pa = list(st["parents_dfs"])
        dp = list(st["depths_dfs"])
        n = len(pa)
        P = prefill_c2(list(st["prefix_tokens"]))
        inp = torch.tensor(st["tree_tokens_dfs"], device=device, dtype=torch.long)
        pos = torch.tensor([P + x for x in dp], device=device, dtype=torch.long)
        cos, sin = hf_model.model.rotary_emb(
            torch.empty((1, n, cfg.hidden_size), device=device, dtype=dtype), pos.unsqueeze(0)
        )
        cos, sin = cos.squeeze(0), sin.squeeze(0)
        par_t = torch.tensor([pa], device=device, dtype=torch.int32)
        dep_t = torch.tensor([dp], device=device, dtype=torch.int32)
        pl_t = torch.tensor([P], device=device, dtype=torch.int32)
        cu_t = torch.tensor([0, n], device=device, dtype=torch.int32)
        tp = torch.arange(P, P + n, device=device)
        blks_w = (tp // bs).long()
        inbs_w = (tp % bs).long()

        # SDPA argmax reference on session 0
        sdpa_preds = None
        if session_id == 0:
            m_sdpa = prep_c2("rel_sdpa_cuda_mask", pa, par_t, dep_t, P)
            sdpa_preds = run_verify_c2("rel_sdpa_cuda_mask", m_sdpa, inp, cos, sin, par_t, dep_t, pl_t, cu_t, P, n, blks_w, inbs_w, return_preds=True)

        order = list(active_c2)
        rng.shuffle(order)
        step_res: dict[str, Any] = {}
        for bk in order:
            try:
                mm = prep_c2(bk, pa, par_t, dep_t, P)
                # Warmup once
                run_verify_c2(bk, mm, inp, cos, sin, par_t, dep_t, pl_t, cu_t, P, n, blks_w, inbs_w)
                torch.cuda.synchronize()

                prep_hw_ms = 0.0 if bk == "ours_gw_fused_v3" else _time_host_wall_us(lambda: prep_c2(bk, pa, par_t, dep_t, P), warmup=1, reps=5) / 1000.0
                ve_vals = []
                for _ in range(4):
                    e0.record()
                    run_verify_c2(bk, mm, inp, cos, sin, par_t, dep_t, pl_t, cu_t, P, n, blks_w, inbs_w)
                    e1.record()
                    torch.cuda.synchronize()
                    ve_vals.append(float(e0.elapsed_time(e1)))
                ver_ev_ms = float(np.median(ve_vals))
                tot_hw_ms = _time_host_wall_us(
                    lambda: run_verify_c2(bk, prep_c2(bk, pa, par_t, dep_t, P), inp, cos, sin, par_t, dep_t, pl_t, cu_t, P, n, blks_w, inbs_w),
                    warmup=1, reps=5,
                ) / 1000.0
                attn_vals = []
                for _ in range(2):
                    run_verify_c2(bk, mm, inp, cos, sin, par_t, dep_t, pl_t, cu_t, P, n, blks_w, inbs_w, record_attn_events=True)
                    torch.cuda.synchronize()
                    attn_vals.append(sum(float(ev_a0[li].elapsed_time(ev_a1[li])) for li in range(L)))
                attn_ev_ms = float(np.median(attn_vals))
                argmax_match = None
                if session_id == 0 and sdpa_preds is not None:
                    preds = run_verify_c2(bk, mm, inp, cos, sin, par_t, dep_t, pl_t, cu_t, P, n, blks_w, inbs_w, return_preds=True)
                    argmax_match = int(sum(1 for a, b in zip(preds, sdpa_preds) if a == b))
                step_res[bk] = {
                    "ok": True,
                    "prep_host_ms": round(prep_hw_ms, 4),
                    "verify_event_ms": round(ver_ev_ms, 4),
                    "total_step_host_ms": round(tot_hw_ms, 4),
                    "attn_36l_event_ms": round(attn_ev_ms, 4),
                    "argmax_match_vs_sdpa": argmax_match,
                }
            except Exception as exc:
                torch.cuda.synchronize()
                step_res[bk] = {"ok": False, "error": f"{type(exc).__name__}: {exc}"}
        append_jsonl(c2_jsonl, {
            "session_id": session_id, "step_idx_in_30": s_idx, "prompt_idx": int(st["prompt_idx"]),
            "category": st["category"], "P_natural": P, "N": n, "order": order, "results": step_res,
        })
        if (s_idx + 1) % 10 == 0 or s_idx == 0:
            print(f"[exp_c s{session_id}] C2 step {s_idx + 1}/{len(step_list)} (P={P}, N={n}) elapsed={time.perf_counter() - t_sess0:.1f}s", flush=True)

    telem_post = capture_gpu_telemetry()
    meta_payload = {
        "protocol_id": "r8_exp_c_specialized_baselines_v1",
        "session_id": session_id,
        "seed": SESSION_SEEDS[session_id],
        "smoke": smoke,
        "elapsed_s": round(time.perf_counter() - t_sess0, 2),
        "provenance": provenance_dict(),
        "telemetry_pre": telem_pre,
        "telemetry_post": telem_post,
        "compat_matrix": compat_matrix,
        "active_c1": active_c1,
        "active_c2": active_c2,
    }
    meta_json.write_text(json.dumps(meta_payload, indent=2) + "\n")
    print(f"[exp_c s{session_id}] DONE in {meta_payload['elapsed_s']:.1f}s", flush=True)
    return meta_payload


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--session-id", type=int, required=True, choices=[0, 1, 2, 3, 4])
    ap.add_argument("--out-dir", type=str, required=True)
    ap.add_argument("--model-path", type=str, default="HuggingFaceTB/SmolLM3-3B")
    ap.add_argument("--replay-path", type=str, default=str(REPO_ROOT / ".cache/artifacts/final_confirmation/smollm3_fixed_steps.json"))
    ap.add_argument("--trees-path", type=str, default=str(REPO_ROOT / "results/final_confirmation/independent_spec_trees.jsonl"))
    ap.add_argument("--upstream-root", type=str, default="")
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()
    run_exp_c_session(
        session_id=args.session_id,
        out_dir=Path(args.out_dir),
        model_path=args.model_path,
        replay_path=Path(args.replay_path),
        trees_path=Path(args.trees_path),
        upstream_root=Path(args.upstream_root) if args.upstream_root else None,
        smoke=args.smoke,
    )


if __name__ == "__main__":
    main()
