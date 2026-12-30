"""Reproducible CPU-only statistical analysis for R8 Cross-Architecture Validation Campaign.

Analyzes Ada (R7 + R8 Exp B), H100 (R8 Exps A-E), and B200 (R8 Exps A-E) strictly per
architecture (never pooling across architectures into a single average). Distinguishes:
  - Within-allocation OS subprocess sessions (5 per cloud allocation) vs independent allocations.
  - Pre-registered attention-only interaction (I_exec) vs post-protocol prep-inclusive (I_incl).
  - Fixed QAttention implementations vs ex-post family oracle.

Usage:
  python3 experiments/r8_cross_arch/analyze_r8_cross_arch.py --arch ada --exp-b-dir experiments/r8_cross_arch/raw_ada/exp_b --out experiments/r8_cross_arch/analysis_ada_exp_b.json
  python3 experiments/r8_cross_arch/analyze_r8_cross_arch.py --arch h100 --run-dir experiments/r8_cross_arch/raw_h100/r8_h100_confirm_v1 --out experiments/r8_cross_arch/analysis_h100.json
"""
from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np

BOOT_N = 10000
BOOT_SEED = 20260801


def _two_way_boot_gmean(mat: np.ndarray, *, n_boot: int = BOOT_N, seed: int = BOOT_SEED) -> dict[str, Any]:
    """Two-way cluster bootstrap over [n_sessions, n_items] matrix of positive ratios."""
    S, K = mat.shape
    log_m = np.log(mat)
    gm = float(np.exp(np.mean(log_m)))
    sess_gms = [float(np.exp(np.mean(log_m[s]))) for s in range(S)]
    rng = np.random.default_rng(seed)
    if S >= 2 and K >= 2:
        s_idx = rng.integers(0, S, size=(n_boot, S))
        k_idx = rng.integers(0, K, size=(n_boot, K))
        # Vectorized two-way resample: [n_boot, S, K]
        # Chunk to keep memory tiny
        boots = np.empty(n_boot, dtype=np.float64)
        chunk = 1000
        for i0 in range(0, n_boot, chunk):
            i1 = min(n_boot, i0 + chunk)
            sub = log_m[s_idx[i0:i1, :, None], k_idx[i0:i1, None, :]]
            boots[i0:i1] = np.exp(sub.mean(axis=(1, 2)))
        ci_lo, ci_hi = float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))
    elif K >= 2:
        k_idx = rng.integers(0, K, size=(n_boot, K))
        boots = np.exp(log_m[0][k_idx].mean(axis=1))
        ci_lo, ci_hi = float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))
    else:
        ci_lo, ci_hi = gm, gm

    item_gms = np.exp(log_m.mean(axis=0))
    return {
        "gmean": round(gm, 5),
        "ci95": [round(ci_lo, 5), round(ci_hi, 5)],
        "sess_minmax": [round(min(sess_gms), 5), round(max(sess_gms), 5)],
        "n_sessions": int(S),
        "n_items": int(K),
        "item_wins": int(np.sum(item_gms > 1.0)),
        "cell_wins": int(np.sum(mat > 1.0)),
        "cell_total": int(S * K),
        "sess_wins": int(sum(1 for x in sess_gms if x > 1.0)),
    }


def _load_jsonls(directory: Path, prefix: str) -> list[dict[str, Any]]:
    rows = []
    for p in sorted(directory.glob(f"{prefix}*.jsonl")):
        for line in p.read_text().splitlines():
            if line.strip():
                rows.append(json.loads(line))
    return rows


def analyze_exp_a(exp_a_dir: Path) -> dict[str, Any]:
    rows = _load_jsonls(exp_a_dir, "exp_a_s")
    if not rows:
        return {"present": False}
    sessions = sorted({int(r["session_id"]) for r in rows})
    traces = sorted({int(r["trace_idx"]) for r in rows})
    prefixes = sorted({int(r["P"]) for r in rows})
    bks = ["ours_gw_fused_v3", "ours_dfs_fused_v3", "ours_orig_qattn_fused_v3"]

    by_key = {(int(r["session_id"]), int(r["trace_idx"]), int(r["P"])): r["results"] for r in rows}

    # Meta / correctness from s0
    s0_meta_p = exp_a_dir / "exp_a_meta_s0.json"
    s0_meta = json.loads(s0_meta_p.read_text()) if s0_meta_p.exists() else {}

    by_prefix: dict[str, Any] = {}
    for P in prefixes:
        bk_stats: dict[str, Any] = {}
        for bk in bks:
            vals = [by_key[(s, t, P)][bk] for s in sessions for t in traces if (s, t, P) in by_key]
            bk_stats[bk] = {
                "prep_ev_us_mean": round(float(np.mean([v["prep_ev_us"] for v in vals])), 3),
                "standalone_exec_36l_ev_us_med": round(float(np.median([v["standalone_exec_36l_ev_us"] for v in vals])), 2),
                "standalone_total_36l_ev_us_med": round(float(np.median([v["standalone_total_36l_ev_us"] for v in vals])), 2),
                "standalone_total_36l_hw_us_med": round(float(np.median([v["standalone_total_36l_hw_us"] for v in vals])), 2),
                "interleaved_attn_36l_ev_ms_med": round(float(np.median([v["interleaved_attn_36l_ev_ms"] for v in vals])), 4),
                "interleaved_attn_incl_ms_med": round(float(np.median([v["interleaved_attn_36l_ev_ms"] + v["prep_ev_us"] / 1000.0 for v in vals])), 4),
                "interleaved_verify_ev_ms_med": round(float(np.median([v["interleaved_verify_ev_ms"] for v in vals])), 4),
                "interleaved_total_step_hw_ms_med": round(float(np.median([v["interleaved_total_step_hw_ms"] for v in vals])), 4),
                "interleaved_attn_frac_mean": round(float(np.mean([v["interleaved_attn_frac"] for v in vals])), 5),
            }
        pairs: dict[str, Any] = {}
        for pname, cand, ref in [
            ("bitmap_over_gw", "ours_orig_qattn_fused_v3", "ours_gw_fused_v3"),
            ("bitmap_over_dfs", "ours_orig_qattn_fused_v3", "ours_dfs_fused_v3"),
            ("dfs_over_gw", "ours_dfs_fused_v3", "ours_gw_fused_v3"),
        ]:
            p_metrics = {}
            for mlbl, fn in [
                ("standalone_exec_ev", lambda d, c, r: d[r]["standalone_exec_36l_ev_us"] / d[c]["standalone_exec_36l_ev_us"]),
                ("standalone_total_ev", lambda d, c, r: d[r]["standalone_total_36l_ev_us"] / d[c]["standalone_total_36l_ev_us"]),
                ("standalone_total_hw", lambda d, c, r: d[r]["standalone_total_36l_hw_us"] / d[c]["standalone_total_36l_hw_us"]),
                ("interleaved_attn_exec", lambda d, c, r: d[r]["interleaved_attn_36l_ev_ms"] / d[c]["interleaved_attn_36l_ev_ms"]),
                ("interleaved_attn_incl", lambda d, c, r: (d[r]["interleaved_attn_36l_ev_ms"] + d[r]["prep_ev_us"] / 1000.0) / (d[c]["interleaved_attn_36l_ev_ms"] + d[c]["prep_ev_us"] / 1000.0)),
                ("interleaved_step_hw", lambda d, c, r: d[r]["interleaved_total_step_hw_ms"] / d[c]["interleaved_total_step_hw_ms"]),
            ]:
                mat = np.array([[fn(by_key[(s, t, P)], cand, ref) for t in traces] for s in sessions], dtype=np.float64)
                p_metrics[mlbl] = _two_way_boot_gmean(mat)
            pairs[pname] = p_metrics
        by_prefix[str(P)] = {"backends": bk_stats, "pairs": pairs}

    # DiD interaction metrics: BOTH pre-registered I_exec AND post-protocol I_incl!
    interactions: dict[str, Any] = {}
    for pname, cand, ref in [
        ("bitmap_over_gw", "ours_orig_qattn_fused_v3", "ours_gw_fused_v3"),
        ("bitmap_over_dfs", "ours_orig_qattn_fused_v3", "ours_dfs_fused_v3"),
        ("dfs_over_gw", "ours_dfs_fused_v3", "ours_gw_fused_v3"),
    ]:
        interactions[pname] = {}
        for p_lo, p_hi in [(64, 512), (32, 1024)]:
            if p_lo not in prefixes or p_hi not in prefixes:
                continue
            mat_exec = np.empty((len(sessions), len(traces)), dtype=np.float64)
            mat_incl = np.empty((len(sessions), len(traces)), dtype=np.float64)
            for si, s in enumerate(sessions):
                for ti, t in enumerate(traces):
                    lo, hi = by_key[(s, t, p_lo)], by_key[(s, t, p_hi)]
                    r_st_ex = (lo[ref]["standalone_exec_36l_ev_us"] / lo[cand]["standalone_exec_36l_ev_us"]) / (hi[ref]["standalone_exec_36l_ev_us"] / hi[cand]["standalone_exec_36l_ev_us"])
                    r_in_ex = (lo[ref]["interleaved_attn_36l_ev_ms"] / lo[cand]["interleaved_attn_36l_ev_ms"]) / (hi[ref]["interleaved_attn_36l_ev_ms"] / hi[cand]["interleaved_attn_36l_ev_ms"])
                    mat_exec[si, ti] = r_in_ex / r_st_ex

                    r_st_in = (lo[ref]["standalone_total_36l_ev_us"] / lo[cand]["standalone_total_36l_ev_us"]) / (hi[ref]["standalone_total_36l_ev_us"] / hi[cand]["standalone_total_36l_ev_us"])
                    r_in_in = ((lo[ref]["interleaved_attn_36l_ev_ms"] + lo[ref]["prep_ev_us"] / 1000.0) / (lo[cand]["interleaved_attn_36l_ev_ms"] + lo[cand]["prep_ev_us"] / 1000.0)) / (
                        (hi[ref]["interleaved_attn_36l_ev_ms"] + hi[ref]["prep_ev_us"] / 1000.0) / (hi[cand]["interleaved_attn_36l_ev_ms"] + hi[cand]["prep_ev_us"] / 1000.0)
                    )
                    mat_incl[si, ti] = r_in_in / r_st_in
            interactions[pname][f"I_exec_P{p_lo}_vs_P{p_hi}"] = _two_way_boot_gmean(mat_exec)
            interactions[pname][f"I_incl_P{p_lo}_vs_P{p_hi}"] = _two_way_boot_gmean(mat_incl)

    # Argmax parity on s0
    s0_rows = [r for r in rows if int(r["session_id"]) == 0]
    argmax_s0 = {}
    for bk in bks:
        tot_n = sum(int(r["tree"]["actual_n"]) for r in s0_rows)
        tot_m = sum(int(r["results"][bk]["argmax_match_vs_sdpa"] or 0) for r in s0_rows)
        argmax_s0[bk] = {"match_pct": round(100.0 * tot_m / max(tot_n, 1), 3), "total_nodes": tot_n}

    return {
        "present": True,
        "n_sessions": len(sessions),
        "n_traces": len(traces),
        "prefixes": prefixes,
        "correctness_gate_s0": s0_meta.get("correctness_gate", {}),
        "argmax_vs_sdpa_s0": argmax_s0,
        "by_prefix": by_prefix,
        "interactions": interactions,
    }


def analyze_exp_b(exp_b_dir: Path) -> dict[str, Any]:
    rows = _load_jsonls(exp_b_dir, "exp_b_s")
    if not rows:
        return {"present": False}
    sessions = sorted({int(r["session_id"]) for r in rows})
    traces = sorted({int(r["trace_idx"]) for r in rows})
    prefixes = sorted({int(r["P"]) for r in rows})
    bks = ["ours_gw_fused_v3", "ours_dfs_fused_v3", "ours_orig_qattn_fused_v3"]
    by_key = {(int(r["session_id"]), int(r["trace_idx"]), int(r["P"])): r["results"] for r in rows}
    s0_meta_p = exp_b_dir / "exp_b_meta_s0.json"
    s0_meta = json.loads(s0_meta_p.read_text()) if s0_meta_p.exists() else {}

    by_prefix: dict[str, Any] = {}
    for P in prefixes:
        bk_stats = {}
        for bk in bks:
            vals = [by_key[(s, t, P)][bk] for s in sessions for t in traces if (s, t, P) in by_key]
            g_tot_ok = all(v.get("total_capture_ok") for v in vals)
            ee = float(np.median([v["eager_exec_36l_ev_us"] for v in vals]))
            et_ev = float(np.median([v["eager_total_36l_ev_us"] for v in vals]))
            et_hw = float(np.median([v["eager_total_36l_hw_us"] for v in vals]))
            ge = float(np.median([v["graph_exec_36l_ev_us"] for v in vals])) if all(v.get("exec_capture_ok") for v in vals) else None
            gt_ev = float(np.median([v["graph_total_36l_ev_us"] for v in vals])) if g_tot_ok else None
            gt_hw = float(np.median([v["graph_total_36l_hw_us"] for v in vals])) if g_tot_ok else None
            # Paired eager/graph speedup
            sp_hw = None
            if g_tot_ok:
                mat_sp = np.array([[by_key[(s, t, P)][bk]["eager_total_36l_hw_us"] / by_key[(s, t, P)][bk]["graph_total_36l_hw_us"] for t in traces] for s in sessions])
                sp_hw = _two_way_boot_gmean(mat_sp)
            bk_stats[bk] = {
                "total_capture_ok": g_tot_ok,
                "eager_exec_ev_us_med": round(ee, 2),
                "eager_total_ev_us_med": round(et_ev, 2),
                "eager_total_hw_us_med": round(et_hw, 2),
                "graph_exec_ev_us_med": round(ge, 2) if ge is not None else None,
                "graph_total_ev_us_med": round(gt_ev, 2) if gt_ev is not None else None,
                "graph_total_hw_us_med": round(gt_hw, 2) if gt_hw is not None else None,
                "host_overhead_saved_us": round(et_hw - gt_hw, 2) if gt_hw is not None else None,
                "graph_speedup_hw": sp_hw,
                "capture_total_ms_med": round(float(np.median([v["capture_total_ms"] for v in vals if v.get("capture_total_ms") is not None])), 3) if g_tot_ok else None,
            }
        pairs = {}
        for pname, cand, ref in [
            ("bitmap_over_gw", "ours_orig_qattn_fused_v3", "ours_gw_fused_v3"),
            ("bitmap_over_dfs", "ours_orig_qattn_fused_v3", "ours_dfs_fused_v3"),
            ("dfs_over_gw", "ours_dfs_fused_v3", "ours_gw_fused_v3"),
        ]:
            pm = {}
            for mkey in ["eager_total_36l_ev_us", "eager_total_36l_hw_us", "graph_exec_36l_ev_us", "graph_total_36l_ev_us", "graph_total_36l_hw_us"]:
                if all(by_key[(s, t, P)][cand].get(mkey) is not None and by_key[(s, t, P)][ref].get(mkey) is not None for s in sessions for t in traces):
                    mat = np.array([[by_key[(s, t, P)][ref][mkey] / by_key[(s, t, P)][cand][mkey] for t in traces] for s in sessions], dtype=np.float64)
                    pm[mkey] = _two_way_boot_gmean(mat)
            pairs[pname] = pm
        by_prefix[str(P)] = {"backends": bk_stats, "pairs": pairs}

    return {
        "present": True,
        "n_sessions": len(sessions),
        "n_traces": len(traces),
        "prefixes": prefixes,
        "dynamic_mutation_gate_s0": s0_meta.get("dynamic_mutation_gate", {}),
        "by_prefix": by_prefix,
    }


def analyze_exp_c(exp_c_dir: Path) -> dict[str, Any]:
    c1_rows = _load_jsonls(exp_c_dir, "exp_c1_attn_s")
    c2_rows = _load_jsonls(exp_c_dir, "exp_c2_verify_s")
    s0_meta_p = exp_c_dir / "exp_c_meta_s0.json"
    s0_meta = json.loads(s0_meta_p.read_text()) if s0_meta_p.exists() else {}
    if not c1_rows and not c2_rows:
        return {"present": False}

    c1_summary: dict[str, Any] = {}
    cfgs = sorted({r["label"] for r in c1_rows})
    for lbl in cfgs:
        sub = [r for r in c1_rows if r["label"] == lbl]
        all_bks = sorted({bk for r in sub for bk in r["results"].keys()})
        bk_d = {}
        for bk in all_bks:
            ok_v = [r["results"][bk] for r in sub if bk in r["results"] and r["results"][bk].get("ok")]
            if not ok_v:
                bk_d[bk] = {"ok": False}
                continue
            tot_h = [v["total_36l_host_us"] for v in ok_v]
            tot_e = [v["total_36l_event_us"] for v in ok_v if v.get("total_36l_event_us") is not None]
            bk_d[bk] = {
                "ok": True,
                "n_sessions": len(ok_v),
                "prep_host_us_med": round(float(np.median([v["prep_host_us"] for v in ok_v])), 2),
                "exec_36l_event_us_med": round(float(np.median([v["exec_36l_event_us"] for v in ok_v])), 2),
                "total_36l_event_us_med": round(float(np.median(tot_e)), 2) if tot_e else None,
                "total_36l_host_us_med": round(float(np.median(tot_h)), 2),
                "total_36l_host_us_minmax": [round(min(tot_h), 2), round(max(tot_h), 2)],
            }
        valid_bks = [(bk, d["total_36l_host_us_med"]) for bk, d in bk_d.items() if d.get("ok")]
        winner = min(valid_bks, key=lambda x: x[1])[0] if valid_bks else None
        q_valid = [(bk, d["total_36l_host_us_med"]) for bk, d in bk_d.items() if d.get("ok") and bk.startswith("ours_")]
        q_oracle = min(q_valid, key=lambda x: x[1])[0] if q_valid else None
        c1_summary[lbl] = {"B": sub[0]["B"], "N": sub[0]["N"], "winner_overall": winner, "qattn_oracle_winner": q_oracle, "backends": bk_d}

    c2_summary: dict[str, Any] = {}
    if c2_rows:
        sessions = sorted({int(r["session_id"]) for r in c2_rows})
        steps = sorted({int(r["step_idx_in_30"]) for r in c2_rows})
        by_key = {(int(r["session_id"]), int(r["step_idx_in_30"])): r["results"] for r in c2_rows}
        all_bks = sorted({bk for r in c2_rows for bk in r["results"].keys()})
        bk_c2 = {}
        for bk in all_bks:
            sess_means = []
            attn_means = []
            prep_means = []
            ok_all = True
            for s in sessions:
                vals = [by_key[(s, st)][bk] for st in steps if (s, st) in by_key and bk in by_key[(s, st)] and by_key[(s, st)][bk].get("ok")]
                if len(vals) != len(steps):
                    ok_all = False
                    break
                sess_means.append(float(np.mean([v["total_step_host_ms"] for v in vals])))
                attn_means.append(float(np.mean([v["attn_36l_event_ms"] for v in vals])))
                prep_means.append(float(np.mean([v["prep_host_ms"] for v in vals])))
            if not ok_all:
                bk_c2[bk] = {"ok": False}
                continue
            s0_rows = [r for r in c2_rows if int(r["session_id"]) == 0]
            tot_n = sum(int(r["N"]) for r in s0_rows)
            tot_m = sum(int(r["results"][bk].get("argmax_match_vs_sdpa") or 0) for r in s0_rows)
            bk_c2[bk] = {
                "ok": True,
                "n_sessions": len(sessions),
                "n_steps": len(steps),
                "total_step_host_ms_mean": round(float(np.mean(sess_means)), 4),
                "total_step_host_5sess_minmax": [round(min(sess_means), 4), round(max(sess_means), 4)],
                "attn_36l_event_ms_mean": round(float(np.mean(attn_means)), 4),
                "prep_host_ms_mean": round(float(np.mean(prep_means)), 4),
                "argmax_vs_sdpa_s0_pct": round(100.0 * tot_m / max(tot_n, 1), 3),
            }
        # Paired comparisons vs rel_sdpa_cuda_mask and flashmask_v4_native_gpu_prep
        c2_pairs = {}
        for cand in ["ours_orig_qattn_fused_v3", "ours_dfs_fused_v3", "ours_gw_fused_v3"]:
            if not bk_c2.get(cand, {}).get("ok"):
                continue
            for ref in ["rel_sdpa_cuda_mask", "rel_spancast_cuda_mask", "flashmask_v4_native_gpu_prep", "fasttree_split", "binflash_split_gqa"]:
                if not bk_c2.get(ref, {}).get("ok"):
                    continue
                mat = np.array([[by_key[(s, st)][ref]["total_step_host_ms"] / by_key[(s, st)][cand]["total_step_host_ms"] for st in steps] for s in sessions])
                c2_pairs[f"{cand}_vs_{ref}"] = _two_way_boot_gmean(mat)
        c2_summary = {"backends": bk_c2, "pairs_total_step_hw": c2_pairs}

    return {
        "present": True,
        "compat_matrix_s0": s0_meta.get("compat_matrix", {}),
        "c1_attn_p512": c1_summary,
        "c2_verify_natural_30": c2_summary,
    }


def analyze_exp_d(exp_d_dir: Path) -> dict[str, Any]:
    rows = _load_jsonls(exp_d_dir, "exp_d_s")
    if not rows:
        return {"present": False}
    val_p = exp_d_dir / "exp_d_val_s0.jsonl"
    val_rows = [json.loads(l) for l in val_p.read_text().splitlines() if l.strip()] if val_p.exists() else []
    val_best: dict[str, str] = {}
    by_ck_val = defaultdict(list)
    for vr in val_rows:
        if vr.get("ok"):
            by_ck_val[vr["ckpt"]].append((vr["backend"], vr["val_median_ms"]))
    for ck, lst in by_ck_val.items():
        val_best[ck] = min(lst, key=lambda x: x[1])[0]

    ckpts = sorted({r["ckpt"] for r in rows})
    sessions = sorted({int(r["session_id"]) for r in rows})
    by_ckpt = {}
    for ck in ckpts:
        sub = [r for r in rows if r["ckpt"] == ck and r.get("ok")]
        bks = sorted({r["backend"] for r in sub})
        batches = sorted({int(r["batch_idx"]) for r in sub})
        bk_d = {}
        mat_by_bk = {}
        for bk in bks:
            bsub = [r for r in sub if r["backend"] == bk]
            if len(bsub) < len(sessions) * len(batches):
                bk_d[bk] = {"ok": False, "n_obs": len(bsub)}
                continue
            by_sb = {(int(r["session_id"]), int(r["batch_idx"])): r for r in bsub}
            mat = np.array([[by_sb[(s, bi)]["wall_ms"] for bi in batches] for s in sessions], dtype=np.float64)
            mat_by_bk[bk] = mat
            med = float(np.median(mat))
            s_meds = [float(np.median(mat[si])) for si in range(len(sessions))]
            s0_sub = [by_sb[(0, bi)] for bi in batches]
            tot_u = len(batches) * 64
            bk_d[bk] = {
                "ok": True,
                "median_ms": round(med, 3),
                "sess_med_minmax_ms": [round(min(s_meds), 3), round(max(s_meds), 3)],
                "qps_median": round(1000.0 * 64 / max(med, 1e-6), 1),
                "certified_pct_s0": round(100.0 * sum(r["n_certified"] for r in s0_sub) / tot_u, 3),
                "fallback_pct_s0": round(100.0 * sum(r["n_fallback"] for r in s0_sub) / tot_u, 3),
                "fp64_set_agree_pct_s0": round(100.0 * sum(r["fp64_set_match"] for r in s0_sub if r["fp64_set_match"] is not None) / tot_u, 3),
                "fp64_ord_agree_pct_s0": round(100.0 * sum(r["fp64_ord_match"] for r in s0_sub if r["fp64_ord_match"] is not None) / tot_u, 3),
            }
        pairs = {}
        for cand in ["ours_gw_fused_v3", "ours_dfs_fused_v3", "ours_orig_qattn_fused_v3"]:
            if cand not in mat_by_bk:
                continue
            for ref in ["rel_flex", "rel_sdpa_cuda_mask"]:
                if ref in mat_by_bk:
                    pairs[f"{cand}_vs_{ref}"] = _two_way_boot_gmean(mat_by_bk[ref] / mat_by_bk[cand])
            vb = val_best.get(ck)
            if vb and vb in mat_by_bk:
                pairs[f"{cand}_vs_val_selected_{vb}"] = _two_way_boot_gmean(mat_by_bk[vb] / mat_by_bk[cand])
        by_ckpt[ck] = {"val_selected_baseline": val_best.get(ck), "backends": bk_d, "pairs": pairs}

    return {"present": True, "n_sessions": len(sessions), "n_checkpoints": len(ckpts), "by_checkpoint": by_ckpt}


def analyze_exp_e(exp_e_dir: Path) -> dict[str, Any]:
    rows = _load_jsonls(exp_e_dir, "exp_e_s")
    if not rows:
        return {"present": False}
    s0_meta_p = exp_e_dir / "exp_e_meta_s0.json"
    s0_meta = json.loads(s0_meta_p.read_text()) if s0_meta_p.exists() else {}
    cfgs = sorted({r["name"] for r in rows})
    by_cfg = {}
    for nm in cfgs:
        sub = [r for r in rows if r["name"] == nm]
        all_bks = sorted({bk for r in sub for bk in r["kernels"].keys()})
        kd = {}
        for bk in all_bks:
            ok_v = [r["kernels"][bk] for r in sub if bk in r["kernels"] and r["kernels"][bk].get("ok")]
            if not ok_v:
                errs = [r["kernels"][bk].get("error") for r in sub if bk in r["kernels"] and not r["kernels"][bk].get("ok")]
                kd[bk] = {"ok": False, "error": errs[0] if errs else "failed"}
                continue
            s2 = [v["scope2_us"] for v in ok_v]
            s1 = [v["scope1_us"] for v in ok_v]
            ms = [v["meta_us"] for v in ok_v]
            sass = next((v["sass"] for v in ok_v if v.get("sass")), {})
            kd[bk] = {
                "ok": True,
                "n_sessions": len(ok_v),
                "scope1_us_med": round(float(np.median(s1)), 2),
                "meta_us_med": round(float(np.median(ms)), 2),
                "scope2_us_med": round(float(np.median(s2)), 2),
                "scope2_us_minmax": [round(min(s2), 2), round(max(s2), 2)],
                "sass": sass,
            }
        # Ratios vs rel_sdpa_cuda_mask
        ratios_vs_sdpa = {}
        if kd.get("rel_sdpa_cuda_mask", {}).get("ok"):
            sdpa_s2 = kd["rel_sdpa_cuda_mask"]["scope2_us_med"]
            for bk, d in kd.items():
                if bk != "rel_sdpa_cuda_mask" and d.get("ok"):
                    ratios_vs_sdpa[bk] = round(sdpa_s2 / d["scope2_us_med"], 4)
        by_cfg[nm] = {
            "B": sub[0]["B"], "P": sub[0]["P"], "N": sub[0]["N"],
            "HQ": sub[0]["HQ"], "HKV": sub[0]["HKV"], "GQA": sub[0]["GQA"],
            "D": sub[0]["D"], "L": sub[0]["L"],
            "kernels": kd,
            "scope2_speedup_vs_sdpa": ratios_vs_sdpa,
        }
    return {"present": True, "ncu_probe_s0": s0_meta.get("ncu_probe", {}), "by_config": by_cfg}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--arch", type=str, required=True)
    ap.add_argument("--run-dir", type=str, default="")
    ap.add_argument("--exp-b-dir", type=str, default="")
    ap.add_argument("--out", type=str, required=True)
    args = ap.parse_args()

    out: dict[str, Any] = {"arch": args.arch}
    if args.run_dir:
        rd = Path(args.run_dir)
        st_p = rd / "campaign_state.json"
        if st_p.exists():
            out["campaign_state"] = json.loads(st_p.read_text())
        out["exp_a"] = analyze_exp_a(rd / "exp_a")
        out["exp_b"] = analyze_exp_b(rd / "exp_b")
        out["exp_c"] = analyze_exp_c(rd / "exp_c")
        out["exp_d"] = analyze_exp_d(rd / "exp_d")
        out["exp_e"] = analyze_exp_e(rd / "exp_e")
    elif args.exp_b_dir:
        out["exp_b"] = analyze_exp_b(Path(args.exp_b_dir))

    out_p = Path(args.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(out, indent=2) + "\n")
    print(f"Wrote analysis -> {out_p}")


if __name__ == "__main__":
    main()
