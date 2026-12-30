"""Environment safety, provenance capture, and statistical helpers.

Enforces temp/cache redirection away from root (/) into .cache/work_tmp inside
the repo, captures reproducible provenance without ever logging secrets, and
provides paired bootstrap CIs and Benjamini-Hochberg FDR adjustment.
"""
from __future__ import annotations

import json
import math
import os
import platform
import subprocess
import time
from pathlib import Path
from typing import Any, Sequence

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
WORK_TMP = REPO_ROOT / ".cache" / "work_tmp"


def configure_safe_env() -> dict[str, str]:
    """Redirect temp, Triton, Torch-extension, and XDG caches to /home."""
    paths = {
        "TMPDIR": WORK_TMP / "tmp",
        "TEMP": WORK_TMP / "tmp",
        "TMP": WORK_TMP / "tmp",
        "TRITON_CACHE_DIR": WORK_TMP / "triton",
        "TORCH_EXTENSIONS_DIR": WORK_TMP / "torch_ext",
        "XDG_CACHE_HOME": WORK_TMP / "xdg",
    }
    configured = {}
    for key, path in paths.items():
        path.mkdir(parents=True, exist_ok=True)
        os.environ[key] = str(path)
        configured[key] = str(path)
    # Keep existing HF cache intact if already present.
    hf_default = Path.home() / ".cache" / "huggingface"
    if "HF_HOME" not in os.environ and hf_default.exists():
        os.environ["HF_HOME"] = str(hf_default)
        configured["HF_HOME"] = str(hf_default)
    return configured


def _git_info() -> dict[str, Any]:
    try:
        sha = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=REPO_ROOT, text=True
        ).strip()
        dirty = bool(
            subprocess.check_output(
                ["git", "status", "--porcelain"], cwd=REPO_ROOT, text=True
            ).strip()
        )
        return {"commit_sha": sha, "dirty": dirty}
    except Exception as exc:
        return {"commit_sha": "unknown", "error": str(exc)}


def provenance_dict(extra: dict[str, Any] | None = None) -> dict[str, Any]:
    """Capture hardware/software/git provenance without secrets."""
    info: dict[str, Any] = {
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "python": platform.python_version(),
        "platform": platform.platform(),
        "git": _git_info(),
        "env_overrides": {
            k: os.environ.get(k, "")
            for k in (
                "TMPDIR",
                "TRITON_CACHE_DIR",
                "TORCH_EXTENSIONS_DIR",
                "HF_HOME",
                "CUDA_VISIBLE_DEVICES",
            )
        },
    }
    try:
        import torch

        info["torch"] = torch.__version__
        info["cuda_runtime"] = torch.version.cuda
        info["cuda_available"] = torch.cuda.is_available()
        if torch.cuda.is_available():
            props = torch.cuda.get_device_properties(0)
            info["gpu"] = {
                "name": props.name,
                "compute_capability": f"{props.major}.{props.minor}",
                "total_memory_bytes": props.total_memory,
                "multi_processor_count": props.multi_processor_count,
            }
            try:
                drv = subprocess.check_output(
                    ["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"],
                    text=True,
                ).strip().splitlines()[0]
                info["gpu"]["driver_version"] = drv
            except Exception:
                pass
    except Exception as exc:
        info["torch_error"] = str(exc)

    for pkg in ("triton", "transformers", "flashinfer", "numpy", "datasets"):
        try:
            mod = __import__(pkg)
            info[pkg] = getattr(mod, "__version__", "unknown")
        except Exception:
            info[pkg] = None

    if extra:
        # Defensive check against accidentally serializing tokens.
        for k in extra:
            if any(s in k.lower() for s in ("token", "secret", "password", "key")):
                raise ValueError(f"Refusing to log sensitive provenance key: {k}")
        info["extra"] = extra
    return info


def paired_bootstrap_ci(
    values: Sequence[float],
    *,
    n_boot: int = 10000,
    alpha: float = 0.05,
    seed: int = 0,
    stat: str = "mean",
) -> dict[str, float]:
    """Compute percentile bootstrap CI on a 1-D array of paired observations."""
    arr = np.asarray(values, dtype=np.float64)
    if arr.size == 0:
        raise ValueError("values must be non-empty")
    if stat not in ("mean", "median"):
        raise ValueError(f"unsupported stat: {stat}")
    rng = np.random.default_rng(seed)
    fn = np.mean if stat == "mean" else np.median
    point = float(fn(arr))
    if arr.size == 1:
        return {"point": point, "lo": point, "hi": point, "n": 1, "std": 0.0}
    idx = rng.integers(0, arr.size, size=(n_boot, arr.size))
    samples = fn(arr[idx], axis=1)
    lo = float(np.quantile(samples, alpha / 2.0))
    hi = float(np.quantile(samples, 1.0 - alpha / 2.0))
    return {
        "point": point,
        "lo": lo,
        "hi": hi,
        "n": int(arr.size),
        "std": float(np.std(arr, ddof=1)),
    }


def paired_bootstrap_pvalue(
    diffs: Sequence[float],
    *,
    n_boot: int = 10000,
    seed: int = 0,
) -> float:
    """Two-sided bootstrap test of H0: mean(diffs) == 0."""
    arr = np.asarray(diffs, dtype=np.float64)
    if arr.size < 2:
        return 1.0
    rng = np.random.default_rng(seed)
    obs = abs(float(np.mean(arr)))
    centered = arr - np.mean(arr)
    idx = rng.integers(0, arr.size, size=(n_boot, arr.size))
    boot_means = np.abs(np.mean(centered[idx], axis=1))
    return float((np.sum(boot_means >= obs) + 1) / (n_boot + 1))


def benjamini_hochberg(pvalues: Sequence[float]) -> list[float]:
    """Return Benjamini-Hochberg FDR-adjusted q-values preserving input order."""
    m = len(pvalues)
    if m == 0:
        return []
    order = np.argsort(pvalues)
    q = np.empty(m, dtype=np.float64)
    prev = 1.0
    for rank in range(m, 0, -1):
        idx = order[rank - 1]
        val = min(prev, float(pvalues[idx]) * m / rank)
        q[idx] = val
        prev = val
    return [float(x) for x in q]


def write_json(path: str | Path, obj: Any) -> Path:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(obj, indent=2) + "\n")
    return p


def append_jsonl(path: str | Path, row: dict[str, Any]) -> Path:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("a") as f:
        f.write(json.dumps(row) + "\n")
    return p


def required_share(target_speedup: float, kernel_speedup: float) -> float:
    """Amdahl required replaceable fraction for desired E2E speedup."""
    if kernel_speedup <= 1.0:
        return math.inf
    return (1.0 - 1.0 / target_speedup) / (1.0 - 1.0 / kernel_speedup)
