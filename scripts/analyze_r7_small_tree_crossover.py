"""Reproducible CPU-only statistical analysis for R7 Small-Tree Prefix x Context experiment.

Implements the frozen statistical protocol in PROTOCOL.json:
  - Collapses technical reps (already per-cell medians in raw JSONL) across 5 fresh OS sessions
    and 30 independent prompts (10 code, 10 nlg, 10 math).
  - Computes two-way cluster percentile bootstrap geometric means and 95% CIs (10,000 resamples
    drawing 5 sessions and 30 prompts simultaneously; fixed seed 20260701).
  - Computes strict 5-session [min, max] ranges and directional win counts (k/30 prompts, k/150 prompt-sessions).
  - Quantifies the context x prefix interaction:
      (a) Attention-level context multiplier I_attn_exec(P) = S_interleaved_attn(P) / S_standalone_exec(P)
          and prep-inclusive I_attn_incl(P) = S_interleaved_attn_plus_prep(P) / S_standalone_total_ev(P).
      (b) Within-context prefix slope: S(P=64)/S(P=512) and S(P=32)/S(P=1024).
      (c) Difference-in-differences interaction ratio across P=64 vs P=512 between contexts.

Works both inside `experiments/r7_small_tree_crossover/` and inside packaged artifacts (`artifact/qattention-v1.3.0/`).
"""
from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent
if (SCRIPT_DIR.parent / "data" / "r7_small_tree_crossover").exists():
    RAW_DIR = SCRIPT_DIR.parent / "data" / "r7_small_tree_crossover"
    OUT_PATH = RAW_DIR / "r7_small_tree_analysis.json"
else:
    RAW_DIR = SCRIPT_DIR / "raw"
    OUT_PATH = SCRIPT_DIR / "r7_small_tree_analysis.json"

PREFIX_LENGTHS = [32, 64, 128, 256, 512, 1024]
BACKENDS = ["ours_gw_fused_v3", "ours_dfs_fused_v3", "ours_orig_qattn_fused_v3"]
N_BOOT = 10_000
BOOT_SEED = 20260701


def twoway_cluster_gmean_ci(log_mat: np.ndarray, rng: np.random.Generator) -> dict[str, Any]:
    """Two-way cluster bootstrap over shape [n_sessions, n_prompts] of log-ratios."""
    ns, np_ = log_mat.shape
    point = float(np.exp(log_mat.mean()))
    s_idx = rng.integers(0, ns, size=(N_BOOT, ns))
    p_idx = rng.integers(0, np_, size=(N_BOOT, np_))
    # Vectorized bootstrap: draw [N_BOOT, ns, np_]
    vals = log_mat[s_idx[:, :, None], p_idx[:, None, :]].mean(axis=(1, 2))
    lo, hi = np.percentile(np.exp(vals), [2.5, 97.5])
    sess_gms = np.exp(log_mat.mean(axis=1))
    prompt_gms = np.exp(log_mat.mean(axis=0))
    return {
        "gmean": round(point, 5),
        "ci95": [round(float(lo), 5), round(float(hi), 5)],
        "sess_5_minmax": [round(float(sess_gms.min()), 5), round(float(sess_gms.max()), 5)],
        "prompt_wins_of_30": int(np.sum(prompt_gms > 1.0)),
        "cell_wins_of_150": int(np.sum(log_mat > 0.0)),
        "sess_wins_of_5": int(np.sum(sess_gms > 1.0)),
    }


def main() -> None:
    rows_by_key: dict[tuple[int, int, int], dict[str, Any]] = {}
    session_metas = []
    for sid in range(5):
        jl = RAW_DIR / f"r7_small_tree_s{sid}.jsonl"
        assert jl.exists(), f"Missing {jl}"
        for line in jl.read_text().splitlines():
            if not line.strip():
                continue
            r = json.loads(line)
            rows_by_key[(int(r["session_id"]), int(r["trace_idx"]), int(r["P"]))] = r
        mp = RAW_DIR / f"r7_session_meta_s{sid}.json"
        if mp.exists():
            session_metas.append(json.loads(mp.read_text()))

    assert len(rows_by_key) == 5 * 30 * 6, f"Expected 900 rows, got {len(rows_by_key)}"

    # Tree descriptors across 30 traces
    trees = [rows_by_key[(0, t, 32)]["tree"] for t in range(30)]
    cats = [rows_by_key[(0, t, 32)]["category"] for t in range(30)]
    pnats = [rows_by_key[(0, t, 32)]["p_natural"] for t in range(30)]
    tree_summary = {
        "n_traces": 30,
        "categories": {c: cats.count(c) for c in sorted(set(cats))},
        "actual_n_minmax_med": [min(x["actual_n"] for x in trees), max(x["actual_n"] for x in trees), float(np.median([x["actual_n"] for x in trees]))],
        "max_depth_minmax_med": [min(x["max_depth"] for x in trees), max(x["max_depth"] for x in trees), float(np.median([x["max_depth"] for x in trees]))],
        "max_union_minmax_med": [min(x["max_union_size"] for x in trees), max(x["max_union_size"] for x in trees), float(np.median([x["max_union_size"] for x in trees]))],
        "density_pct_minmax_med": [round(min(x["density_pct"] for x in trees), 2), round(max(x["density_pct"] for x in trees), 2), round(float(np.median([x["density_pct"] for x in trees])), 2)],
        "p_natural_minmax_med": [min(pnats), max(pnats), float(np.median(pnats))],
    }

    # Session 0 argmax agreement summary across 30 traces x 6 P
    argmax_summary: dict[str, Any] = {}
    for bk in BACKENDS:
        tot_nodes = 0
        tot_match = 0
        by_p = {}
        for P in PREFIX_LENGTHS:
            pn, pm = 0, 0
            for t in range(30):
                r = rows_by_key[(0, t, P)]
                pn += int(r["tree"]["actual_n"])
                pm += int(r["results"][bk]["argmax_match_vs_sdpa"])
            by_p[str(P)] = round(100.0 * pm / pn, 3)
            tot_nodes += pn
            tot_match += pm
        argmax_summary[bk] = {"overall_pct": round(100.0 * tot_match / tot_nodes, 3), "total_nodes": tot_nodes, "by_P_pct": by_p}

    # Extract [5, 30] matrices per (P, metric, bk)
    def get_mat(P: int, bk: str, metric: str) -> np.ndarray:
        arr = np.empty((5, 30), dtype=np.float64)
        for s in range(5):
            for t in range(30):
                res = rows_by_key[(s, t, P)]["results"][bk]
                if metric == "interleaved_attn_plus_prep_us":
                    arr[s, t] = res["interleaved_attn_36l_ev_ms"] * 1000.0 + res["prep_ev_us"]
                elif metric == "interleaved_attn_ev_us":
                    arr[s, t] = res["interleaved_attn_36l_ev_ms"] * 1000.0
                else:
                    arr[s, t] = float(res[metric])
        return arr

    rng = np.random.default_rng(BOOT_SEED)
    by_prefix: dict[str, Any] = {}

    contrasts = [
        ("bitmap_over_gw", "ours_gw_fused_v3", "ours_orig_qattn_fused_v3"),
        ("bitmap_over_dfs", "ours_dfs_fused_v3", "ours_orig_qattn_fused_v3"),
        ("dfs_over_gw", "ours_gw_fused_v3", "ours_dfs_fused_v3"),
    ]

    for P in PREFIX_LENGTHS:
        p_entry: dict[str, Any] = {"backends": {}, "contrasts": {}, "winners": {}, "context_interaction": {}}
        for bk in BACKENDS:
            prep_ev = get_mat(P, bk, "prep_ev_us")
            prep_hw = get_mat(P, bk, "prep_hw_us")
            st_ex = get_mat(P, bk, "standalone_exec_36l_ev_us")
            st_te = get_mat(P, bk, "standalone_total_36l_ev_us")
            st_th = get_mat(P, bk, "standalone_total_36l_hw_us")
            in_ve = get_mat(P, bk, "interleaved_verify_ev_ms")
            in_th = get_mat(P, bk, "interleaved_total_step_hw_ms")
            in_at = get_mat(P, bk, "interleaved_attn_ev_us")
            in_ap = get_mat(P, bk, "interleaved_attn_plus_prep_us")
            in_fr = get_mat(P, bk, "interleaved_attn_frac")
            p_entry["backends"][bk] = {
                "prep_ev_us_mean": round(float(prep_ev.mean()), 2),
                "prep_hw_us_mean": round(float(prep_hw.mean()), 2),
                "standalone_exec_36l_ev_us_mean": round(float(st_ex.mean()), 2),
                "standalone_exec_36l_ev_us_med": round(float(np.median(st_ex)), 2),
                "standalone_total_36l_ev_us_mean": round(float(st_te.mean()), 2),
                "standalone_total_36l_ev_us_med": round(float(np.median(st_te)), 2),
                "standalone_total_36l_hw_us_mean": round(float(st_th.mean()), 2),
                "standalone_total_36l_hw_us_med": round(float(np.median(st_th)), 2),
                "interleaved_verify_ev_ms_mean": round(float(in_ve.mean()), 4),
                "interleaved_total_step_hw_ms_mean": round(float(in_th.mean()), 4),
                "interleaved_total_step_hw_ms_5sess_minmax": [round(float(in_th.mean(axis=1).min()), 4), round(float(in_th.mean(axis=1).max()), 4)],
                "interleaved_attn_36l_ev_us_mean": round(float(in_at.mean()), 2),
                "interleaved_attn_36l_ev_us_med": round(float(np.median(in_at)), 2),
                "interleaved_attn_plus_prep_us_mean": round(float(in_ap.mean()), 2),
                "interleaved_attn_frac_pct_mean": round(float(in_fr.mean() * 100.0), 3),
            }

        # 3-way winners across 30 prompts (mean across 5 sessions) and 150 cells
        for metric_lbl, metric_key in [
            ("standalone_total_ev", "standalone_total_36l_ev_us"),
            ("standalone_total_hw", "standalone_total_36l_hw_us"),
            ("standalone_exec_ev", "standalone_exec_36l_ev_us"),
            ("interleaved_total_step_hw", "interleaved_total_step_hw_ms"),
            ("interleaved_verify_ev", "interleaved_verify_ev_ms"),
            ("interleaved_attn_plus_prep", "interleaved_attn_plus_prep_us"),
        ]:
            mats = {bk: get_mat(P, bk, metric_key) for bk in BACKENDS}
            prompt_w = {bk: 0 for bk in BACKENDS}
            cell_w = {bk: 0 for bk in BACKENDS}
            for t in range(30):
                best = min(BACKENDS, key=lambda b: float(mats[b][:, t].mean()))
                prompt_w[best] += 1
            for s in range(5):
                for t in range(30):
                    best = min(BACKENDS, key=lambda b: float(mats[b][s, t]))
                    cell_w[best] += 1
            p_entry["winners"][metric_lbl] = {"of_30_prompts": prompt_w, "of_150_cells": cell_w}

        # Pairwise contrasts across all key metrics
        for cname, ref_bk, tst_bk in contrasts:
            c_res = {}
            for m_lbl, m_key in [
                ("standalone_exec_ev", "standalone_exec_36l_ev_us"),
                ("standalone_total_ev", "standalone_total_36l_ev_us"),
                ("standalone_total_hw", "standalone_total_36l_hw_us"),
                ("interleaved_attn_ev", "interleaved_attn_ev_us"),
                ("interleaved_attn_plus_prep", "interleaved_attn_plus_prep_us"),
                ("interleaved_verify_ev", "interleaved_verify_ev_ms"),
                ("interleaved_total_step_hw", "interleaved_total_step_hw_ms"),
            ]:
                log_s = np.log(get_mat(P, ref_bk, m_key) / get_mat(P, tst_bk, m_key))
                c_res[m_lbl] = twoway_cluster_gmean_ci(log_s, rng)
            p_entry["contrasts"][cname] = c_res

            # Context interaction at this P: I(P) = S_interleaved / S_standalone
            log_s_int_exec = np.log(get_mat(P, ref_bk, "interleaved_attn_ev_us") / get_mat(P, tst_bk, "interleaved_attn_ev_us"))
            log_s_std_exec = np.log(get_mat(P, ref_bk, "standalone_exec_36l_ev_us") / get_mat(P, tst_bk, "standalone_exec_36l_ev_us"))
            log_s_int_incl = np.log(get_mat(P, ref_bk, "interleaved_attn_plus_prep_us") / get_mat(P, tst_bk, "interleaved_attn_plus_prep_us"))
            log_s_std_incl = np.log(get_mat(P, ref_bk, "standalone_total_36l_ev_us") / get_mat(P, tst_bk, "standalone_total_36l_ev_us"))
            p_entry["context_interaction"][cname] = {
                "I_exec_interleaved_over_standalone": twoway_cluster_gmean_ci(log_s_int_exec - log_s_std_exec, rng),
                "I_prep_incl_interleaved_over_standalone": twoway_cluster_gmean_ci(log_s_int_incl - log_s_std_incl, rng),
            }

        by_prefix[str(P)] = p_entry

    # Prefix slopes and Difference-in-Differences (P=64 vs P=512 and P=32 vs P=1024)
    did_summary: dict[str, Any] = {}
    for cname, ref_bk, tst_bk in contrasts:
        def _log_s(P: int, m_key: str) -> np.ndarray:
            return np.log(get_mat(P, ref_bk, m_key) / get_mat(P, tst_bk, m_key))

        did_summary[cname] = {
            "prefix_slope_standalone_total_ev_P64_over_P512": twoway_cluster_gmean_ci(
                _log_s(64, "standalone_total_36l_ev_us") - _log_s(512, "standalone_total_36l_ev_us"), rng
            ),
            "prefix_slope_interleaved_attn_incl_P64_over_P512": twoway_cluster_gmean_ci(
                _log_s(64, "interleaved_attn_plus_prep_us") - _log_s(512, "interleaved_attn_plus_prep_us"), rng
            ),
            "prefix_slope_interleaved_step_hw_P64_over_P512": twoway_cluster_gmean_ci(
                _log_s(64, "interleaved_total_step_hw_ms") - _log_s(512, "interleaved_total_step_hw_ms"), rng
            ),
            "did_context_x_prefix_P64_vs_P512_prep_incl": twoway_cluster_gmean_ci(
                (_log_s(64, "interleaved_attn_plus_prep_us") - _log_s(512, "interleaved_attn_plus_prep_us"))
                - (_log_s(64, "standalone_total_36l_ev_us") - _log_s(512, "standalone_total_36l_ev_us")),
                rng,
            ),
            "did_context_x_prefix_P32_vs_P1024_prep_incl": twoway_cluster_gmean_ci(
                (_log_s(32, "interleaved_attn_plus_prep_us") - _log_s(1024, "interleaved_attn_plus_prep_us"))
                - (_log_s(32, "standalone_total_36l_ev_us") - _log_s(1024, "standalone_total_36l_ev_us")),
                rng,
            ),
        }

    # Per-category check at P=64 and P=512 for Bitmap vs GW
    by_category: dict[str, Any] = {}
    for cat in ("code", "math", "nlg"):
        idxs = [t for t in range(30) if cats[t] == cat]
        by_category[cat] = {}
        for P in PREFIX_LENGTHS:
            st_gw = get_mat(P, "ours_gw_fused_v3", "standalone_total_36l_hw_us")[:, idxs]
            st_bt = get_mat(P, "ours_orig_qattn_fused_v3", "standalone_total_36l_hw_us")[:, idxs]
            in_gw = get_mat(P, "ours_gw_fused_v3", "interleaved_total_step_hw_ms")[:, idxs]
            in_bt = get_mat(P, "ours_orig_qattn_fused_v3", "interleaved_total_step_hw_ms")[:, idxs]
            by_category[cat][str(P)] = {
                "standalone_hw_bitmap_over_gw_gm": round(float(np.exp(np.log(st_gw / st_bt).mean())), 4),
                "interleaved_hw_bitmap_over_gw_gm": round(float(np.exp(np.log(in_gw / in_bt).mean())), 4),
            }

    out = {
        "protocol_id": "r7_small_tree_prefix_context_crossover_v1",
        "n_sessions": 5,
        "n_traces": 30,
        "prefix_lengths": PREFIX_LENGTHS,
        "boot_resamples": N_BOOT,
        "boot_seed": BOOT_SEED,
        "tree_summary": tree_summary,
        "correctness_gate_s0": session_metas[0].get("correctness_gate") if session_metas else None,
        "argmax_vs_sdpa_s0": argmax_summary,
        "session_elapsed_s": [m.get("elapsed_s") for m in session_metas],
        "by_prefix": by_prefix,
        "prefix_slopes_and_did": did_summary,
        "by_category": by_category,
    }
    OUT_PATH.write_text(json.dumps(out, indent=2) + "\n")
    print(f"Wrote {OUT_PATH}")

    # Concise terminal table
    print("\n=== R7 SUMMARY: STANDALONE 36L vs INTERLEAVED SMOLLM3-3B (B=1, N=77-96, 30 traces x 5 sessions) ===")
    print(f"{'P':>4s} | {'Std HW (us) GW / DFS / Bit':>28s} | {'Std Bit/GW [95% CI]':>24s} | {'Int Attn+P (us) GW/DFS/Bit':>28s} | {'Int Step (ms) GW/DFS/Bit':>26s} | {'Step Bit/GW [95% CI]':>24s} | {'I_incl [95% CI]':>22s}")
    for P in PREFIX_LENGTHS:
        e = by_prefix[str(P)]
        b = e["backends"]
        c_bg = e["contrasts"]["bitmap_over_gw"]
        ci_st = c_bg["standalone_total_hw"]
        ci_sp = c_bg["interleaved_total_step_hw"]
        ix = e["context_interaction"]["bitmap_over_gw"]["I_prep_incl_interleaved_over_standalone"]
        print(
            f"{P:4d} | "
            f"{b['ours_gw_fused_v3']['standalone_total_36l_hw_us_mean']:7.0f} / {b['ours_dfs_fused_v3']['standalone_total_36l_hw_us_mean']:7.0f} / {b['ours_orig_qattn_fused_v3']['standalone_total_36l_hw_us_mean']:7.0f} | "
            f"{ci_st['gmean']:.4f} [{ci_st['ci95'][0]:.4f}, {ci_st['ci95'][1]:.4f}] | "
            f"{b['ours_gw_fused_v3']['interleaved_attn_plus_prep_us_mean']:7.0f} / {b['ours_dfs_fused_v3']['interleaved_attn_plus_prep_us_mean']:7.0f} / {b['ours_orig_qattn_fused_v3']['interleaved_attn_plus_prep_us_mean']:7.0f} | "
            f"{b['ours_gw_fused_v3']['interleaved_total_step_hw_ms_mean']:6.2f} / {b['ours_dfs_fused_v3']['interleaved_total_step_hw_ms_mean']:6.2f} / {b['ours_orig_qattn_fused_v3']['interleaved_total_step_hw_ms_mean']:6.2f} | "
            f"{ci_sp['gmean']:.4f} [{ci_sp['ci95'][0]:.4f}, {ci_sp['ci95'][1]:.4f}] | "
            f"{ix['gmean']:.4f} [{ix['ci95'][0]:.4f}, {ix['ci95'][1]:.4f}]"
        )


if __name__ == "__main__":
    main()
