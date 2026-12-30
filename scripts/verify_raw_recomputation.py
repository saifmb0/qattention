"""Tier-1 raw recomputation verification for QAttention artifact v1.0.0.

Recomputes every 12-config shared-prefix (P=512) 5-session median, [min, max] range,
timing-boundary residual, fixed-vs-oracle summary, and pretrained SmolLM3-3B 30-step x 5-session
mean and two-way cluster bootstrap 95% CI (10,000 resamples, seeds 20260401..20260405) directly
from raw per-session JSONL logs in data/specialized_r4/, asserting exact agreement with
data/specialized_r4/specialized_r4_results.json.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "specialized_r4"

QATTN_MEMBERS = ["ours_gw_fused_v3", "ours_dfs_fused_v3", "ours_orig_qattn_fused_v3"]
GPU_PREP_BACKENDS = {
    "ours_gw_fused_v3",
    "ours_dfs_fused_v3",
    "ours_orig_qattn_fused_v3",
    "rel_sdpa_cuda_mask",
    "rel_spancast_cuda_mask",
    "flashmask_fa2_native_gpu_prep",
    "flashmask_fa2_split_gpu_prep",
}


def _gmean_ratio(num: list[float], den: list[float]) -> float:
    return float(np.exp(np.mean(np.log(np.asarray(num, dtype=np.float64) / np.asarray(den, dtype=np.float64)))))


def _twoway_cluster_gmean_ci(log_ratios: np.ndarray, n_boot: int = 10000, seed: int = 20260401) -> tuple[float, float, float]:
    S, P = log_ratios.shape
    pt = float(np.exp(log_ratios.mean()))
    rng = np.random.default_rng(seed)
    idx_s = rng.integers(0, S, size=(n_boot, S))
    idx_p = rng.integers(0, P, size=(n_boot, P))
    boots = np.empty(n_boot, dtype=np.float64)
    chunk = 1000
    for start in range(0, n_boot, chunk):
        end = min(n_boot, start + chunk)
        sub = log_ratios[idx_s[start:end, :, None], idx_p[start:end, None, :]]
        boots[start:end] = np.exp(sub.mean(axis=(1, 2)))
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return round(pt, 4), round(float(lo), 4), round(float(hi), 4)


def main() -> None:
    ref = json.loads((DATA / "specialized_r4_results.json").read_text())
    attn_rows = [json.loads(l) for s in range(5) for l in (DATA / f"_r4_attn_s{s}.jsonl").read_text().splitlines() if l.strip()]
    ver_rows = [json.loads(l) for s in range(5) for l in (DATA / f"_r4_verify_s{s}.jsonl").read_text().splitlines() if l.strip()]
    assert len(attn_rows) == 60, f"Expected 60 raw attn rows (12x5), got {len(attn_rows)}"
    assert len(ver_rows) == 150, f"Expected 150 raw verify rows (30x5), got {len(ver_rows)}"

    all_backends = list(ref["attention_36l_p512"]["N32_code"]["backends"].keys())
    labels = list(dict.fromkeys(r["label"] for r in attn_rows))
    assert labels == list(ref["attention_36l_p512"].keys())

    # 1. Recompute 12-config P=512 summaries
    attn_checks = 0
    rebuilt_attn: dict[str, Any] = {}
    for lbl in labels:
        sub = [r for r in attn_rows if r["label"] == lbl]
        ref_cfg = ref["attention_36l_p512"][lbl]
        bks_d: dict[str, Any] = {}
        for bk in all_backends:
            pe_raw = [next(r for r in sub if r["session_id"] == s)["results"][bk]["prep_event_us"] for s in range(5)]
            ph = [next(r for r in sub if r["session_id"] == s)["results"][bk]["prep_host_us"] for s in range(5)]
            ee = [next(r for r in sub if r["session_id"] == s)["results"][bk]["exec_36l_event_us"] for s in range(5)]
            eh = [next(r for r in sub if r["session_id"] == s)["results"][bk]["exec_36l_host_us"] for s in range(5)]
            te_raw = [next(r for r in sub if r["session_id"] == s)["results"][bk]["total_36l_event_us"] for s in range(5)]
            th = [next(r for r in sub if r["session_id"] == s)["results"][bk]["total_36l_host_us"] for s in range(5)]
            bit_th = [next(r for r in sub if r["session_id"] == s)["results"]["ours_orig_qattn_fused_v3"]["total_36l_host_us"] for s in range(5)]
            fmg_th = [next(r for r in sub if r["session_id"] == s)["results"]["flashmask_fa2_native_gpu_prep"]["total_36l_host_us"] for s in range(5)]

            pe_med = round(float(np.median(pe_raw)), 2) if all(x is not None for x in pe_raw) else None
            ph_med = round(float(np.median(ph)), 2)
            ee_med = round(float(np.median(ee)), 2)
            eh_med = round(float(np.median(eh)), 2)
            te_med = round(float(np.median(te_raw)), 2) if all(x is not None for x in te_raw) else None
            th_med = round(float(np.median(th)), 2)

            got_d = {
                "prep_event_us_med": pe_med,
                "prep_host_us_med": ph_med,
                "exec_36l_event_us_med": ee_med,
                "exec_36l_host_us_med": eh_med,
                "total_36l_event_us_med": te_med,
                "total_36l_host_us_med": th_med,
                "total_36l_host_5sess_minmax": [round(min(th), 2), round(max(th), 2)],
                "reconcile_exec_host_minus_event_us": round(eh_med - ee_med, 2),
                "reconcile_total_host_minus_sum_host_us": round(th_med - (ph_med + eh_med), 2),
                "ratio_vs_bitmap_gmean": round(_gmean_ratio(th, bit_th), 4),
                "ratio_vs_fmn_gpu_gmean": round(_gmean_ratio(th, fmg_th), 4),
                "per_session_total_host_us": [round(x, 2) for x in th],
            }
            exp_d = ref_cfg["backends"][bk]
            for k, v in got_d.items():
                assert v == exp_d[k], f"Mismatch attn {lbl}/{bk}/{k}: recomputed={v} vs stored={exp_d[k]}"
                attn_checks += 1
            bks_d[bk] = got_d
        winner_tot = min(all_backends, key=lambda b: bks_d[b]["total_36l_host_us_med"])
        winner_qattn = min(QATTN_MEMBERS, key=lambda b: bks_d[b]["total_36l_host_us_med"])
        assert winner_tot == ref_cfg["winner_total_36l_host"]
        assert winner_qattn == ref_cfg["winner_qattn_oracle_host"]
        rebuilt_attn[lbl] = {"winner_total_36l_host": winner_tot, "winner_qattn_oracle_host": winner_qattn, "backends": bks_d}

    # 2. Recompute fixed-vs-oracle across 12 configs
    fo_checks = 0
    for cand, exp in ref["fixed_vs_oracle_p512_12configs"].items():
        cand_tots, fmg_tots, fmc_tots, sdpa_tots = [], [], [], []
        wins_ov = wins_fmg = wins_5 = 0
        for lbl in labels:
            bks = rebuilt_attn[lbl]["backends"]
            if cand == "qattn_family_oracle":
                wb = rebuilt_attn[lbl]["winner_qattn_oracle_host"]
                c_s = bks[wb]["per_session_total_host_us"]
                c_med = bks[wb]["total_36l_host_us_med"]
                if rebuilt_attn[lbl]["winner_total_36l_host"] in QATTN_MEMBERS:
                    wins_ov += 1
            else:
                c_s = bks[cand]["per_session_total_host_us"]
                c_med = bks[cand]["total_36l_host_us_med"]
                if rebuilt_attn[lbl]["winner_total_36l_host"] == cand:
                    wins_ov += 1
            fmg_s = bks["flashmask_fa2_native_gpu_prep"]["per_session_total_host_us"]
            fmg_med = bks["flashmask_fa2_native_gpu_prep"]["total_36l_host_us_med"]
            cand_tots.append(c_med)
            fmg_tots.append(fmg_med)
            fmc_tots.append(bks["flashmask_fa2_native_cpu_prep"]["total_36l_host_us_med"])
            sdpa_tots.append(bks["rel_sdpa_cuda_mask"]["total_36l_host_us_med"])
            if c_med < fmg_med:
                wins_fmg += 1
            if sum(1 for a, b in zip(c_s, fmg_s) if a < b) == 5:
                wins_5 += 1
        sp_fmg = [b / a for a, b in zip(cand_tots, fmg_tots)]
        sp_fmc = [b / a for a, b in zip(cand_tots, fmc_tots)]
        sp_sdpa = [b / a for a, b in zip(cand_tots, sdpa_tots)]
        got_fo = {
            "overall_wins_of_12": wins_ov,
            "wins_vs_fmn_gpu_of_12": wins_fmg,
            "wins_5of5_sessions_vs_fmn_gpu_of_12": wins_5,
            "speedup_vs_fmn_gpu_gmean": round(float(np.exp(np.mean(np.log(sp_fmg)))), 4),
            "speedup_vs_fmn_gpu_minmax": [round(min(sp_fmg), 4), round(max(sp_fmg), 4)],
            "speedup_vs_fmn_cpu_gmean": round(float(np.exp(np.mean(np.log(sp_fmc)))), 4),
            "speedup_vs_sdpa_gmean": round(float(np.exp(np.mean(np.log(sp_sdpa)))), 4),
        }
        for k, v in got_fo.items():
            assert v == exp[k], f"Mismatch fixed_vs_oracle {cand}/{k}: recomputed={v} vs stored={exp[k]}"
            fo_checks += 1

    # 3. Recompute SmolLM3-3B 30-step x 5-session verification & two-way cluster bootstrap 95% CIs
    ver_mat: dict[str, dict[str, np.ndarray]] = {}
    for bk in all_backends:
        ver_mat[bk] = {}
        for mkey in ["prep_host_ms", "verify_event_ms", "verify_host_ms", "total_step_host_ms", "attn_36L_event_ms"]:
            mat = np.empty((5, 30), dtype=np.float64)
            for s in range(5):
                ss = sorted([r for r in ver_rows if r["session_id"] == s], key=lambda x: x["step_idx_sel"])
                for i, r in enumerate(ss):
                    mat[s, i] = float(r["results"][bk][mkey])
            ver_mat[bk][mkey] = mat

    ver_checks = 0
    s0 = [r for r in ver_rows if r["session_id"] == 0]
    for bk in all_backends:
        exp = ref["smollm3_full_model_verification"][bk]
        tot_m = ver_mat[bk]["total_step_host_ms"]
        vev_m = ver_mat[bk]["verify_event_ms"]
        phw_m = ver_mat[bk]["prep_host_ms"]
        att_m = ver_mat[bk]["attn_36L_event_ms"]
        sm_tot = [round(float(tot_m[s].mean()), 4) for s in range(5)]

        tot_bit_pt, tot_bit_lo, tot_bit_hi = _twoway_cluster_gmean_ci(
            np.log(tot_m / ver_mat["ours_orig_qattn_fused_v3"]["total_step_host_ms"]), seed=20260401
        )
        tot_fmg_pt, tot_fmg_lo, tot_fmg_hi = _twoway_cluster_gmean_ci(
            np.log(tot_m / ver_mat["flashmask_fa2_native_gpu_prep"]["total_step_host_ms"]), seed=20260402
        )
        sp_sdpa_pt, sp_sdpa_lo, sp_sdpa_hi = _twoway_cluster_gmean_ci(
            np.log(ver_mat["rel_sdpa_cuda_mask"]["total_step_host_ms"] / tot_m), seed=20260403
        )
        att_bit_pt, att_bit_lo, att_bit_hi = _twoway_cluster_gmean_ci(
            np.log(att_m / ver_mat["ours_orig_qattn_fused_v3"]["attn_36L_event_ms"]), seed=20260404
        )
        ver_bit_pt, ver_bit_lo, ver_bit_hi = _twoway_cluster_gmean_ci(
            np.log(vev_m / ver_mat["ours_orig_qattn_fused_v3"]["verify_event_ms"]), seed=20260405
        )
        tot_nodes = sum(r["results"][bk]["n_nodes"] for r in s0)
        tot_agree = sum(r["results"][bk]["argmax_agree_count"] for r in s0)

        got_v = {
            "prep_host_ms_mean": round(float(phw_m.mean()), 4),
            "verify_event_ms_mean": round(float(vev_m.mean()), 4),
            "total_step_host_ms_mean": round(float(tot_m.mean()), 4),
            "total_step_host_5sess_minmax": [min(sm_tot), max(sm_tot)],
            "attn_36L_event_ms_mean": round(float(att_m.mean()), 4),
            "ratio_bk_over_bitmap_total_twoway": {"gmean": tot_bit_pt, "ci95": [tot_bit_lo, tot_bit_hi]},
            "ratio_bk_over_fmn_gpu_total_twoway": {"gmean": tot_fmg_pt, "ci95": [tot_fmg_lo, tot_fmg_hi]},
            "speedup_sdpa_over_bk_total_twoway": {"gmean": sp_sdpa_pt, "ci95": [sp_sdpa_lo, sp_sdpa_hi]},
            "ratio_bk_over_bitmap_verify_event_twoway": {"gmean": ver_bit_pt, "ci95": [ver_bit_lo, ver_bit_hi]},
            "ratio_bk_over_bitmap_attn_event_twoway": {"gmean": att_bit_pt, "ci95": [att_bit_lo, att_bit_hi]},
            "argmax_agree_pct": round(100.0 * tot_agree / tot_nodes, 2),
        }
        for k, v in got_v.items():
            assert v == exp[k], f"Mismatch verify {bk}/{k}: recomputed={v} vs stored={exp[k]}"
            ver_checks += 1

    print(
        f"[PASS] Tier-1 raw JSONL recomputation matched specialized_r4_results.json exactly: "
        f"{attn_checks} attention checks, {fo_checks} fixed-vs-oracle checks, {ver_checks} SmolLM3-3B CI/mean checks."
    )


if __name__ == "__main__":
    main()
