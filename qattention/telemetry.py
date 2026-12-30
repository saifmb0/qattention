"""GPU telemetry capture, block-based timing, and hierarchical bootstrap stats (`src/journal_v2/stats_and_telemetry.py`)."""
from __future__ import annotations

import math
import subprocess
from typing import Any, Callable, Sequence

import numpy as np
import torch


def capture_gpu_telemetry() -> dict[str, Any]:
    """Capture live GPU clock, temp, power, memory, and interfering compute processes."""
    info: dict[str, Any] = {}
    try:
        q = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=name,clocks.current.graphics,clocks.current.memory,temperature.gpu,power.draw,memory.used,memory.total,utilization.gpu,pstate",
                "--format=csv,noheader,nounits",
            ],
            text=True,
            timeout=5,
        ).strip().splitlines()[0]
        parts = [x.strip() for x in q.split(",")]
        info["gpu_state"] = dict(
            zip(
                ("name", "clock_gr_mhz", "clock_mem_mhz", "temp_c", "power_w", "mem_used_mib", "mem_total_mib", "util_gpu_pct", "pstate"),
                parts,
            )
        )
    except Exception as ex:
        info["gpu_state_error"] = str(ex)
    try:
        procs = subprocess.check_output(
            ["nvidia-smi", "--query-compute-apps=pid,process_name,used_memory", "--format=csv,noheader"],
            text=True,
            timeout=5,
        ).strip()
        info["compute_processes"] = [ln.strip() for ln in procs.splitlines() if ln.strip()]
    except Exception as ex:
        info["compute_processes_error"] = str(ex)
    return info


def time_kernel_blocks_us(
    fn: Callable[[], Any],
    *,
    warmup: int = 8,
    n_blocks: int = 5,
    reps_per_block: int = 10,
    min_block_ms: float = 5.0,
) -> dict[str, Any]:
    """Time `fn` in `n_blocks` warmed CUDA-event blocks, auto-scaling reps if block < `min_block_ms`."""
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    ev0 = torch.cuda.Event(enable_timing=True)
    ev1 = torch.cuda.Event(enable_timing=True)
    # Pilot single call to pick reps so each block spans >= min_block_ms (amortizes launch overhead/timer quant)
    ev0.record()
    fn()
    ev1.record()
    torch.cuda.synchronize()
    est_ms = max(ev0.elapsed_time(ev1), 0.005)
    reps = max(reps_per_block, min(200, math.ceil(min_block_ms / est_ms)))

    block_us: list[float] = []
    for _ in range(n_blocks):
        ev0.record()
        for _ in range(reps):
            fn()
        ev1.record()
        torch.cuda.synchronize()
        block_us.append((ev0.elapsed_time(ev1) * 1000.0) / reps)
    arr = np.asarray(block_us, dtype=np.float64)
    med = float(np.median(arr))
    mean = float(np.mean(arr))
    sd = float(np.std(arr, ddof=1)) if len(arr) > 1 else 0.0
    iqr = float(np.percentile(arr, 75) - np.percentile(arr, 25))
    return {
        "median_us": round(med, 3),
        "mean_us": round(mean, 3),
        "std_us": round(sd, 3),
        "cv": round(sd / max(mean, 1e-9), 4),
        "iqr_us": round(iqr, 3),
        "block_us": [round(float(x), 3) for x in block_us],
        "n_blocks": n_blocks,
        "reps_per_block": reps,
    }


def paired_cluster_bootstrap_ratio(
    ref_vals: Sequence[float] | np.ndarray,
    cand_vals: Sequence[float] | np.ndarray,
    *,
    clusters: Sequence[Any] | None = None,
    n_boot: int = 10000,
    seed: int = 2026,
    stat: str = "median",
) -> dict[str, Any]:
    """Paired cluster-aware percentile bootstrap CI for `stat(ref) / stat(cand)`.

    When `clusters` is provided (e.g., `(session_id, batch_idx)` or `topo_seed`), resamples
    WHOLE clusters rather than individual technical replays (preventing pseudoreplication!).
    """
    r = np.asarray(ref_vals, dtype=np.float64)
    c = np.asarray(cand_vals, dtype=np.float64)
    assert len(r) == len(c) and len(r) >= 1
    agg = np.median if stat == "median" else np.mean
    obs = float(agg(r) / max(agg(c), 1e-12))

    if clusters is None:
        cl_ids = np.arange(len(r))
    else:
        cl_map: dict[Any, int] = {}
        cl_ids = np.empty(len(r), dtype=np.int64)
        for i, k in enumerate(clusters):
            if k not in cl_map:
                cl_map[k] = len(cl_map)
            cl_ids[i] = cl_map[k]

    n_cl = int(cl_ids.max()) + 1
    if n_cl < 2:
        return {"ratio": round(obs, 4), "ci95_lo": round(obs, 4), "ci95_hi": round(obs, 4), "p_two_sided": 1.0, "n_clusters": n_cl, "n_obs": len(r), "n_boot": n_boot, "p_resolution": round(1.0 / (n_boot + 1), 5)}

    # Pre-group log ratios per cluster for fast exact bootstrap & sign/center test
    cl_r = [r[cl_ids == k] for k in range(n_cl)]
    cl_c = [c[cl_ids == k] for k in range(n_cl)]
    cl_lr = np.asarray([float(np.log(max(agg(cl_r[k]), 1e-12) / max(agg(cl_c[k]), 1e-12))) for k in range(n_cl)], dtype=np.float64)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n_cl, size=(n_boot, n_cl))
    boot_lr = np.mean(cl_lr[idx], axis=1)
    lo = float(math.exp(np.percentile(boot_lr, 2.5)))
    hi = float(math.exp(np.percentile(boot_lr, 97.5)))
    obs_lr = float(np.mean(cl_lr))
    centered = cl_lr - obs_lr
    boot_null = np.abs(np.mean(centered[idx], axis=1))
    pval = float((np.sum(boot_null >= abs(obs_lr)) + 1) / (n_boot + 1))
    return {
        "ratio": round(obs, 4),
        "cluster_gmean_ratio": round(float(math.exp(obs_lr)), 4),
        "ci95_lo": round(lo, 4),
        "ci95_hi": round(hi, 4),
        "p_two_sided": round(pval, 5),
        "n_clusters": n_cl,
        "n_obs": len(r),
        "n_boot": n_boot,
        "p_resolution": round(1.0 / (n_boot + 1), 5),
        "statistically_supported": bool(lo > 1.0 or hi < 1.0),
    }


def bh_fdr(pvals: Sequence[float]) -> list[float]:
    m = len(pvals)
    if m == 0:
        return []
    order = np.argsort(pvals)
    q = np.empty(m, dtype=np.float64)
    prev = 1.0
    for rank in range(m, 0, -1):
        ix = order[rank - 1]
        prev = min(prev, float(pvals[ix]) * m / rank)
        q[ix] = prev
    return [round(float(x), 5) for x in q]


def summarize_samples(vals: Sequence[float], *, include_tail: bool = False) -> dict[str, Any]:
    a = np.asarray(vals, dtype=np.float64)
    d: dict[str, Any] = {
        "n": int(len(a)),
        "median": round(float(np.median(a)), 4),
        "mean": round(float(np.mean(a)), 4),
        "std": round(float(np.std(a, ddof=1)), 4) if len(a) > 1 else 0.0,
        "cv": round(float(np.std(a, ddof=1) / max(np.mean(a), 1e-12)), 4) if len(a) > 1 else 0.0,
        "iqr": round(float(np.percentile(a, 75) - np.percentile(a, 25)), 4),
    }
    if include_tail and len(a) >= 30:
        d["p95"] = round(float(np.percentile(a, 95)), 4)
        d["p99"] = round(float(np.percentile(a, 99)), 4)
    return d
