"""Export machine-readable CSV tables for the QAttention v1.0.0 artifact directly from frozen JSON data."""
from __future__ import annotations

import csv
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
OUT = ROOT / "derived_tables"
OUT.mkdir(parents=True, exist_ok=True)


def write_csv(name: str, header: list[str], rows: list[list[object]]) -> None:
    path = OUT / name
    with path.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)
    print(f"Wrote derived_tables/{name} ({len(rows)} rows)")


def main() -> None:
    # 1. Table S1 / Table 3: 15-cell independent 180-tree crossover
    c1 = json.loads((DATA / "final_confirmation/exp_c1_crossover_and_multilayer.json").read_text())
    rows = []
    for key, v in c1["crossover_replication"].items():
        st = v["paired_speedups_derived_scope2"]["gw_fused_v3_over_orig_qattn_fused_v3"]
        rows.append([
            v["B"], v["target_budget"], v["B"] * v["target_budget"],
            json.dumps(v["agg_scope2_winners"]),
            st["point"], st["twoway_ci95_lo"], st["twoway_ci95_hi"],
            st.get("session_min", ""), st.get("session_max", ""),
        ])
    write_csv("table_crossover_15cells.csv", ["B", "target_N", "B_times_N", "winners_36_trees", "gw_over_bit_gmean", "twoway_ci95_lo", "twoway_ci95_hi", "sess_min", "sess_max"], rows)

    # 2. Table S13: 12-config P=512 x 11 backends (all 6 metrics)
    sp = json.loads((DATA / "specialized_r4/specialized_r4_results.json").read_text())
    rows = []
    for cfg, d in sp["attention_36l_p512"].items():
        for bk, b in d["backends"].items():
            rows.append([
                cfg, d["B"], d["N"], bk,
                b["prep_event_us_med"], b["prep_host_us_med"],
                b["exec_36l_event_us_med"], b["exec_36l_host_us_med"],
                b["total_36l_event_us_med"], b["total_36l_host_us_med"],
                b["total_36l_host_5sess_minmax"][0], b["total_36l_host_5sess_minmax"][1],
                b["reconcile_exec_host_minus_event_us"], b["reconcile_total_host_minus_sum_host_us"],
                b["ratio_vs_fmn_gpu_gmean"], b["ratio_vs_sdpa_gmean"],
            ])
    write_csv(
        "table_s13_s14_specialized_p512.csv",
        ["config", "B", "N", "backend", "prep_event_us", "prep_host_us", "exec_event_us", "exec_host_us", "total_event_us", "total_host_us", "total_host_5s_min", "total_host_5s_max", "delta_eh_minus_ee_us", "delta_th_minus_sum_hw_us", "ratio_vs_fmn_gpu_gmean", "ratio_vs_sdpa_gmean"],
        rows,
    )

    # 3. Table S15: Fixed implementation vs per-config QAttention oracle
    rows = []
    for impl, v in sp["fixed_vs_oracle_p512_12configs"].items():
        rows.append([
            impl, v["is_oracle_upper_bound"], v["overall_wins_of_12"],
            v["wins_vs_fmn_gpu_of_12"], v["wins_5of5_sessions_vs_fmn_gpu_of_12"],
            v["speedup_vs_fmn_gpu_gmean"], v["speedup_vs_fmn_gpu_minmax"][0], v["speedup_vs_fmn_gpu_minmax"][1],
            v["speedup_vs_fmn_cpu_gmean"], v["speedup_vs_sdpa_gmean"],
        ])
    write_csv(
        "table_s15_fixed_vs_oracle.csv",
        ["implementation", "is_oracle_upper_bound", "overall_wins_of_12", "wins_vs_fmn_gpu_of_12", "wins_5of5_vs_fmn_gpu_of_12", "sp_vs_fmn_gpu_gmean", "sp_vs_fmn_gpu_min", "sp_vs_fmn_gpu_max", "sp_vs_fmn_cpu_gmean", "sp_vs_sdpa_gmean"],
        rows,
    )

    # 4. Table S16: SmolLM3-3B full-model verification (11 backends, 30 steps x 5 sessions)
    rows = []
    for bk, v in sp["smollm3_full_model_verification"].items():
        rb = v["ratio_bk_over_bitmap_total_twoway"]
        rs = v["speedup_sdpa_over_bk_total_twoway"]
        rows.append([
            bk, v["prep_event_ms_mean"], v["prep_host_ms_mean"],
            v["verify_event_ms_mean"], v["verify_host_ms_mean"],
            v["total_step_event_ms_mean"], v["total_step_host_ms_mean"],
            v["total_step_host_5sess_minmax"][0], v["total_step_host_5sess_minmax"][1],
            v["attn_36L_event_ms_mean"],
            rb["gmean"], rb["ci95"][0], rb["ci95"][1],
            rs["gmean"], rs["ci95"][0], rs["ci95"][1],
            v["argmax_agree_pct"], v["max_logit_diff_med"],
        ])
    write_csv(
        "table_s16_smollm3_verify.csv",
        ["backend", "prep_event_ms", "prep_host_ms", "verify_event_ms", "verify_host_ms", "total_event_ms", "total_host_ms", "total_host_5s_min", "total_host_5s_max", "attn_36L_event_ms", "bk_over_bit_gmean", "bk_over_bit_ci95_lo", "bk_over_bit_ci95_hi", "sdpa_over_bk_gmean", "sdpa_over_bk_ci95_lo", "sdpa_over_bk_ci95_hi", "argmax_agree_pct", "max_logit_diff_med"],
        rows,
    )

    # 5. Table 6 / Table S5: Six-checkpoint SIDECAR hierarchy
    rec = json.loads((DATA / "reconciled/reconciled_metrics.json").read_text())
    rows = []
    for r in rec["item4_sidecar_sampling_hierarchy"]["records"]:
        rows.append([
            r["ckpt"], r["boundary"], r["B"], r["cand"], r["ref_val_selected"],
            r["cand_med_ms"], r["ref_med_ms"], r["pooled_med_ratio"],
            r["strict_5sess_range"][0], r["strict_5sess_range"][1],
            r["twoway_gmean"], r["twoway_ci95"][0], r["twoway_ci95"][1],
        ])
    write_csv(
        "table_s5_sidecar_hierarchy.csv",
        ["ckpt", "boundary", "B", "candidate", "val_ref", "cand_med_ms", "ref_med_ms", "pooled_med_ratio", "sess5_min", "sess5_max", "twoway_gmean", "twoway_ci95_lo", "twoway_ci95_hi"],
        rows,
    )

    # 6. Table S8: Prospective analytical model cohorts
    p6 = json.loads((DATA / "journal_v2/p6_analytical_model_eval.json").read_text())
    rows = []
    for k, v in p6["by_cohort"].items():
        rows.append([
            k, v["meta_inclusive_pred"]["n"],
            v["trivial_1x"]["mean_rel_err_pct"],
            v["f_tree_only"]["mean_rel_err_pct"],
            v["meta_inclusive_pred"]["mean_rel_err_pct"],
            v["meta_inclusive_pred"].get("pearson_r", ""),
            v["meta_inclusive_pred"].get("sign_accuracy_pct", ""),
        ])
    write_csv("table_s8_analytical_model.csv", ["cohort", "n", "const_1x_mre_pct", "tree_only_mre_pct", "meta_incl_mre_pct", "meta_pearson_r", "meta_sign_acc_pct"], rows)

    # 7. Table S9 / S17: Full-cohort FP64 exhaustive agreement & fallback rates
    c4 = json.loads((DATA / "final_confirmation/exp_c4_full_cohort_correctness.json").read_text())
    rows = []
    for ck, info in c4["checkpoints"].items():
        for bk, b in info["backends"].items():
            rows.append([
                ck, bk,
                b["pass1_users"]["n"], b["fallback_users"]["n"],
                b.get("top1_agree_pct", ""), b.get("set_top10_agree_pct", ""), b.get("ordered_top10_agree_pct", ""),
            ])
    write_csv("table_s9_s17_sidecar_cert_correctness.csv", ["ckpt", "backend", "pass1_users", "fallback_users", "top1_agree_pct", "set10_agree_pct", "ord10_agree_pct"], rows)


if __name__ == "__main__":
    main()
