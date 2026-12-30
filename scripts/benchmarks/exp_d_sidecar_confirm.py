"""R8 Experiment D: Minimal 6-Checkpoint Certified Retrieval Confirmation (H100 / B200).

Evaluates all 6 existing SIDECAR checkpoints (Beauty seeds 1..3, Sports seeds 1..3) at B = 64
online certified retrieval, N_draft = 500, IEEE FP32 (allow_tf32 = False), using the exact
original held-out confirm_test_cohort (16 disjoint batches of 64 = 1,024 users) and val_cohort
(4 batches of 64 on session 0 for validation-selected baseline reporting).

Backends: ours_gw_fused_v3, ours_dfs_fused_v3, ours_orig_qattn_fused_v3, rel_flex, rel_sdpa_cuda_mask.

Records per-batch latency, QPS, certification rate, fallback frequency, pass counts, expanded
nodes, and exact top-10 set & ordered top-10 agreement against the 1,024-user exhaustive FP64
references.
"""
from __future__ import annotations

import argparse
import gc
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

os.environ["TORCHINDUCTOR_COMPILE_THREADS"] = "1"
REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))

from src.pragmatic.env_utils import append_jsonl, configure_safe_env, provenance_dict

configure_safe_env()

import numpy as np
import torch
import torch._inductor.config
from torch.nn.attention.flex_attention import flex_attention

torch._inductor.config.compile_threads = 1

from src.journal_v2.sidecar_v3_serving import SidecarV3Engine
from src.journal_v2.stats_and_telemetry import capture_gpu_telemetry
from src.pragmatic.sidecar_v2_algos import CatalogTrieV2
from src.pragmatic.sidecar_v2_model import SidecarLearnedPosTransformer
from src.pragmatic.sidecar_v2_serving import DraftStore

CHECKPOINTS = [
    ("beauty_seed1", "beauty"),
    ("beauty_seed2", "beauty"),
    ("beauty_seed3", "beauty"),
    ("sports_seed1", "sports"),
    ("sports_seed2", "sports"),
    ("sports_seed3", "sports"),
]

BACKENDS = [
    "ours_gw_fused_v3",
    "ours_dfs_fused_v3",
    "ours_orig_qattn_fused_v3",
    "rel_sdpa_cuda_mask",
    "rel_flex",
]

SESSION_SEEDS = [98401, 98402, 98403, 98404, 98405]
BATCH_SIZE = 64
N_BATCHES = 16


def run_exp_d_session(
    *,
    session_id: int,
    out_dir: Path,
    sidecar_root: Path,
    smoke: bool = False,
) -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    out_jsonl = out_dir / f"exp_d_s{session_id}.jsonl"
    val_jsonl = out_dir / "exp_d_val_s0.jsonl"
    meta_json = out_dir / f"exp_d_meta_s{session_id}.json"
    if out_jsonl.exists():
        out_jsonl.unlink()
    if session_id == 0 and val_jsonl.exists():
        val_jsonl.unlink()

    prev_mm, prev_cn = torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    telem_pre = capture_gpu_telemetry()
    t_sess0 = time.perf_counter()

    try:
        torch._dynamo.config.cache_size_limit = 64
        torch._dynamo.config.accumulated_cache_size_limit = 256
        flex_fn = torch.compile(flex_attention)
        dev = torch.device("cuda")

        seqs_cache = {
            "beauty": {int(k): v for k, v in json.loads((sidecar_root / "seqs" / "beauty_all_seqs.json").read_text()).items()},
            "sports": {int(k): v for k, v in json.loads((sidecar_root / "seqs" / "sports_all_seqs.json").read_text()).items()},
        }

        rng = np.random.default_rng(SESSION_SEEDS[session_id])
        ckpt_list = CHECKPOINTS[:2] if smoke else CHECKPOINTS
        n_batches = 3 if smoke else N_BATCHES
        agreement_summary: dict[str, Any] = {}

        for ck_name, ds in ckpt_list:
            ck_dir = sidecar_root / "checkpoints" / ck_name
            seqs = seqs_cache[ds]
            ckpt = torch.load(ck_dir / "model.pt", map_location="cpu", weights_only=False)
            cfg = ckpt["config"]
            trie = CatalogTrieV2(np.load(ck_dir / "item_sids.npy"))
            store = DraftStore(np.load(ck_dir / "needed_users.npy"), np.load(ck_dir / "draft_model_1old_500.npy"))
            cohorts = json.loads((ck_dir / "cohorts.json").read_text())
            val_users = cohorts["val_cohort"]
            test_users = cohorts["confirm_test_cohort"]

            fp64_ref_p = sidecar_root / "fp64_top10" / f"{ck_name}_fp64_top10.npy"
            fp64_top10 = np.load(fp64_ref_p) if fp64_ref_p.exists() else None

            model = SidecarLearnedPosTransformer(
                **{k: cfg[k] for k in ("vocab_size", "d_model", "n_layers", "n_heads", "d_ff", "max_seq_len", "tie_weights")}
            )
            model.load_state_dict(ckpt["state_dict"])
            model = model.to(dev, dtype=torch.float32).eval()
            eng = SidecarV3Engine(model, trie, dev, torch.float32, flex_fn=flex_fn)

            batches = [test_users[bi * BATCH_SIZE : (bi + 1) * BATCH_SIZE] for bi in range(n_batches)]
            warm_bs = [
                val_users[(wi * BATCH_SIZE) % max(1, len(val_users) - BATCH_SIZE) : (wi * BATCH_SIZE) % max(1, len(val_users) - BATCH_SIZE) + BATCH_SIZE]
                for wi in range(3)
            ]

            # Validation cohort selection on session 0
            if session_id == 0:
                val_batches = [val_users[bi * BATCH_SIZE : (bi + 1) * BATCH_SIZE] for bi in range(min(4, len(val_users) // BATCH_SIZE))]
                for vbn in ("rel_sdpa_cuda_mask", "rel_flex"):
                    try:
                        for wb in warm_bs:
                            eng.serve_batch_fast(vbn, store, wb, [seqs[u][:-1] for u in wb], trie.item_tok_ids, N_draft=500, K=10, use_fp64_norm=False)
                        v_ms = [
                            float(eng.serve_batch_fast(vbn, store, bu, [seqs[u][:-1] for u in bu], trie.item_tok_ids, N_draft=500, K=10, use_fp64_norm=False)["wall_ms"])
                            for bu in val_batches
                        ]
                        append_jsonl(val_jsonl, {
                            "ckpt": ck_name, "dataset": ds, "B": BATCH_SIZE, "backend": vbn,
                            "ok": True, "val_median_ms": round(float(np.median(v_ms)), 4), "n_val_batches": len(v_ms),
                        })
                    except Exception as exc:
                        torch.cuda.synchronize()
                        append_jsonl(val_jsonl, {
                            "ckpt": ck_name, "dataset": ds, "B": BATCH_SIZE, "backend": vbn,
                            "ok": False, "error": f"{type(exc).__name__}: {exc}",
                        })

            order = list(BACKENDS)
            rng.shuffle(order)
            agreement_summary[ck_name] = {}

            for bn in order:
                try:
                    for wb in warm_bs:
                        eng.serve_batch_fast(bn, store, wb, [seqs[u][:-1] for u in wb], trie.item_tok_ids, N_draft=500, K=10, use_fp64_norm=False)
                    torch.cuda.synchronize()

                    n_total_u = 0
                    n_cert = 0
                    n_set_match = 0
                    n_ord_match = 0
                    n_fb_total = 0
                    passes_sum = 0.0
                    exp_nodes_sum = 0.0
                    wall_list = []

                    for bi, bu in enumerate(batches):
                        r = eng.serve_batch_fast(bn, store, bu, [seqs[u][:-1] for u in bu], trie.item_tok_ids, N_draft=500, K=10, use_fp64_norm=False)
                        wm = float(r["wall_ms"])
                        wall_list.append(wm)
                        cert_arr = r["certified"]
                        top_k_arr = r["top_k"]
                        fb_cnt = int(sum(1 for x in r.get("did_fallback", []) if x)) if "did_fallback" in r else int(r.get("n_fallback", 0))
                        # Extract pass counts / expanded nodes safely from engine dict
                        n_passes_b = r.get("passes", r.get("n_passes", None))
                        if isinstance(n_passes_b, (list, tuple, np.ndarray)):
                            mean_passes = float(np.mean(n_passes_b))
                            fb_cnt = int(sum(1 for p in n_passes_b if int(p) > 1))
                        else:
                            mean_passes = float(n_passes_b) if n_passes_b is not None else float("nan")
                        exp_b = r.get("expanded_nodes", r.get("nodes_scored", r.get("total_nodes", None)))
                        mean_exp = float(np.mean(exp_b)) if isinstance(exp_b, (list, tuple, np.ndarray)) else (float(exp_b) if exp_b is not None else float("nan"))

                        b_set_m = None
                        b_ord_m = None
                        if fp64_top10 is not None:
                            b_set_m = 0
                            b_ord_m = 0
                            base_u = bi * BATCH_SIZE
                            for ui, pred_tk in enumerate(top_k_arr):
                                ref_tk = fp64_top10[base_u + ui].tolist()
                                pred_list = [int(x) for x in pred_tk]
                                if set(pred_list) == set(ref_tk):
                                    b_set_m += 1
                                if pred_list == ref_tk:
                                    b_ord_m += 1
                            n_set_match += b_set_m
                            n_ord_match += b_ord_m

                        n_total_u += len(bu)
                        n_cert += int(sum(1 for c in cert_arr if c))
                        n_fb_total += fb_cnt
                        if not np.isnan(mean_passes):
                            passes_sum += mean_passes * len(bu)
                        if not np.isnan(mean_exp):
                            exp_nodes_sum += mean_exp * len(bu)

                        append_jsonl(out_jsonl, {
                            "session_id": session_id, "ckpt": ck_name, "dataset": ds, "B": BATCH_SIZE,
                            "batch_idx": bi, "backend": bn, "ok": True,
                            "wall_ms": round(wm, 4), "qps": round(1000.0 * BATCH_SIZE / max(wm, 1e-6), 2),
                            "n_certified": int(sum(1 for c in cert_arr if c)),
                            "n_fallback": fb_cnt,
                            "mean_passes": round(mean_passes, 4) if not np.isnan(mean_passes) else None,
                            "mean_expanded_nodes": round(mean_exp, 2) if not np.isnan(mean_exp) else None,
                            "fp64_set_match": b_set_m, "fp64_ord_match": b_ord_m,
                        })

                    agreement_summary[ck_name][bn] = {
                        "ok": True,
                        "median_ms": round(float(np.median(wall_list)), 4),
                        "qps_median": round(1000.0 * BATCH_SIZE / max(float(np.median(wall_list)), 1e-6), 1),
                        "n_users": n_total_u,
                        "certified_pct": round(100.0 * n_cert / max(n_total_u, 1), 3),
                        "fallback_pct": round(100.0 * n_fb_total / max(n_total_u, 1), 3),
                        "fp64_set_agree_pct": round(100.0 * n_set_match / max(n_total_u, 1), 3) if fp64_top10 is not None else None,
                        "fp64_ord_agree_pct": round(100.0 * n_ord_match / max(n_total_u, 1), 3) if fp64_top10 is not None else None,
                    }
                except Exception as exc:
                    torch.cuda.synchronize()
                    agreement_summary[ck_name][bn] = {"ok": False, "error": f"{type(exc).__name__}: {exc}"}
                    append_jsonl(out_jsonl, {
                        "session_id": session_id, "ckpt": ck_name, "dataset": ds, "B": BATCH_SIZE,
                        "batch_idx": -1, "backend": bn, "ok": False, "error": f"{type(exc).__name__}: {exc}",
                    })
            print(
                f"[exp_d s{session_id} {ck_name}] "
                + " ".join(
                    f"{k.replace('ours_','').replace('_fused_v3','').replace('rel_','')}="
                    f"{v.get('median_ms', 'ERR')}"
                    for k, v in agreement_summary[ck_name].items()
                ),
                flush=True,
            )
            del model, eng
            torch.cuda.empty_cache()
            gc.collect()

        telem_post = capture_gpu_telemetry()
        meta_payload = {
            "protocol_id": "r8_exp_d_sidecar_confirm_v1",
            "session_id": session_id,
            "seed": SESSION_SEEDS[session_id],
            "smoke": smoke,
            "elapsed_s": round(time.perf_counter() - t_sess0, 2),
            "provenance": provenance_dict(),
            "telemetry_pre": telem_pre,
            "telemetry_post": telem_post,
            "summary": agreement_summary,
        }
        meta_json.write_text(json.dumps(meta_payload, indent=2) + "\n")
        print(f"[exp_d s{session_id}] DONE in {meta_payload['elapsed_s']:.1f}s", flush=True)
        return meta_payload
    finally:
        torch.backends.cuda.matmul.allow_tf32 = prev_mm
        torch.backends.cudnn.allow_tf32 = prev_cn
        try:
            from torch._inductor.async_compile import shutdown_compile_workers
            shutdown_compile_workers()
        except Exception:
            pass


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--session-id", type=int, required=True, choices=[0, 1, 2, 3, 4])
    ap.add_argument("--out-dir", type=str, required=True)
    ap.add_argument("--sidecar-root", type=str, required=True)
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()
    run_exp_d_session(
        session_id=args.session_id,
        out_dir=Path(args.out_dir),
        sidecar_root=Path(args.sidecar_root),
        smoke=args.smoke,
    )


if __name__ == "__main__":
    main()
