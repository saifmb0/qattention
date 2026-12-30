"""R8 Experiment E: Minimal Architectural Negative Controls + Static SASS/Resource Metadata (H100 / B200).

Evaluates the exact three previously characterized negative-control configurations:
  1. D128_GQA1: B=4, P=256, Hq=8,  Hkv=8, D=128, BF16, skewed tree (N=192, d=14, seed=5003), L=36
  2. D128_GQA4: B=4, P=256, Hq=16, Hkv=4, D=128, BF16, skewed tree (N=192, d=14, seed=5003), L=36
  3. D512_GQA2: B=2, P=256, Hq=8,  Hkv=4, D=512, BF16, skewed tree (N=64,  d=14, seed=5003), L=35

Compares:
  - ours_gw_fused_v3, ours_dfs_fused_v3, ours_orig_qattn_fused_v3
  - rel_sdpa_cuda_mask
  - rel_flex (compiled FlexAttention where compatible; cleanly records SMEM/Inductor failures)

Collects static compiled-kernel register, spill, shared-memory, and SASS MMA/LDL/STL counts via
`cuobjdump`, plus a single inexpensive (<2s) `ncu` hardware-counter permission probe on session 0.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
from collections import Counter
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
import torch.nn.functional as F
from torch.nn.attention.flex_attention import create_block_mask, flex_attention

torch._inductor.config.compile_threads = 1

from src.journal_v2.kernels_v3 import (
    _dfs_compact_v3_kernel,
    _grouped_walk_v3_kernel,
    _orig_qattn_v3_kernel,
    choose_gh,
    dfs_compact_v3,
    grouped_walk_v3,
    orig_qattn_v3,
)
from src.journal_v2.meta_cuda import (
    MetaWorkspace,
    build_anc_table_cuda,
    build_orig_qattn_meta_dfs_cuda,
    build_sdpa_mask_cuda,
)
from src.journal_v2.stats_and_telemetry import capture_gpu_telemetry, time_kernel_blocks_us
from src.journal_v2.synthetic_trees import generate_tree

SESSION_SEEDS = [98501, 98502, 98503, 98504, 98505]


def _sass_meta(k_jit) -> dict[str, Any]:
    dc = getattr(k_jit, "device_caches", None)
    if not dc:
        return {}
    ck = None
    for _, tup in dc.items():
        cd = tup[0] if isinstance(tup, tuple) else tup
        if isinstance(cd, dict) and cd:
            ck = list(cd.values())[-1]
    if ck is None:
        return {}
    n_regs = int(getattr(ck, "n_regs", -1))
    n_spills = int(getattr(ck, "n_spills", -1))
    shared = int(getattr(ck.metadata, "shared", -1)) if hasattr(ck, "metadata") else -1
    cuobj = shutil.which("cuobjdump") or "/usr/local/cuda/bin/cuobjdump"
    cls: Counter = Counter()
    tot = 0
    res_line = ""
    try:
        cubin = ck.asm["cubin"]
        with tempfile.NamedTemporaryFile(suffix=".cubin", dir=os.environ.get("TMPDIR")) as f:
            f.write(cubin)
            f.flush()
            out_s = subprocess.check_output([cuobj, "--dump-sass", f.name], text=True, stderr=subprocess.DEVNULL)
            for line in out_s.splitlines():
                m = re.match(r"\s*/\*[0-9a-f]+\*/\s+(?:@!?\w+\s+)?([A-Z0-9_]+)", line)
                if not m:
                    continue
                op = m.group(1)
                tot += 1
                if op.startswith(("HMMA", "MMA", "DMMA", "WGMMA", "UTCMMA", "QGMMA")):
                    cls["mma"] += 1
                elif op.startswith(("LDL", "STL")):
                    cls["ldl_stl"] += 1
            ro = subprocess.check_output([cuobj, "-res-usage", f.name], text=True, stderr=subprocess.DEVNULL)
            res_line = " | ".join(l.strip() for l in ro.splitlines() if "REG:" in l or "LOCAL:" in l or "SMEM:" in l)
    except Exception as ex:
        res_line = str(ex)
    return {
        "n_regs": n_regs,
        "n_spills": n_spills,
        "shared_bytes": shared,
        "sass_total_instr": tot,
        "ldl_stl": cls["ldl_stl"],
        "mma": cls["mma"],
        "cuobjdump_res": res_line,
    }


def _ncu_permission_probe() -> dict[str, Any]:
    """Inexpensive (<2s), non-disruptive hardware-counter permission probe."""
    ncu = shutil.which("ncu") or "/usr/local/cuda/bin/ncu"
    if not os.path.exists(ncu):
        return {"ncu_found": False, "permitted": False, "detail": "ncu binary not installed"}
    try:
        p = subprocess.run(
            [ncu, "--metrics", "sm__cycles_elapsed.sum", "--launch-count", "1",
             sys.executable, "-c", "import torch; x=torch.ones(64,device='cuda'); y=x+1; torch.cuda.synchronize()"],
            capture_output=True, text=True, timeout=15,
        )
        out = (p.stdout or "") + "\n" + (p.stderr or "")
        permitted = (p.returncode == 0) and ("ERR_NVGPUCTRPERM" not in out) and ("sm__cycles_elapsed.sum" in out)
        return {
            "ncu_found": True,
            "returncode": p.returncode,
            "permitted": permitted,
            "output_tail": out.strip().splitlines()[-8:],
        }
    except Exception as exc:
        return {"ncu_found": True, "permitted": False, "detail": f"{type(exc).__name__}: {exc}"}


def run_exp_e_session(
    *,
    session_id: int,
    out_dir: Path,
    smoke: bool = False,
) -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    out_jsonl = out_dir / f"exp_e_s{session_id}.jsonl"
    meta_json = out_dir / f"exp_e_meta_s{session_id}.json"
    if out_jsonl.exists():
        out_jsonl.unlink()

    dev = torch.device("cuda")
    ws = MetaWorkspace(dev)
    telem_pre = capture_gpu_telemetry()
    t_sess0 = time.perf_counter()

    ncu_probe = _ncu_permission_probe() if session_id == 0 else {"note": "run in session 0"}

    sk_p, sk_d, _ = generate_tree("skewed", 192, topo_seed=5003, max_depth=14, order="dfs")
    cfgs = [
        ("D128_GQA1", 4, 256, 8, 8, 128, torch.bfloat16, sk_p, sk_d, 36),
        ("D128_GQA4", 4, 256, 16, 4, 128, torch.bfloat16, sk_p, sk_d, 36),
        ("D512_GQA2", 2, 256, 8, 4, 512, torch.bfloat16, sk_p[:64], sk_d[:64], 35),
    ]
    if smoke:
        cfgs = [cfgs[0], cfgs[2]]

    try:
        torch._dynamo.config.cache_size_limit = 64
        torch._dynamo.config.accumulated_cache_size_limit = 256
        flex_fn = torch.compile(flex_attention)
        rng = np.random.default_rng(SESSION_SEEDS[session_id])

        for nm, B, P, HQ, HKV, D, dt, pn, dn, L in cfgs:
            N = len(pn)
            md = int(dn.max())
            scale = D ** -0.5
            par_t = torch.from_numpy(np.tile(pn, (B, 1))).to(dev, dtype=torch.int32).contiguous()
            dep_t = torch.from_numpy(np.tile(dn, (B, 1))).to(dev, dtype=torch.int32).contiguous()
            pl_t = torch.full((B,), P, dtype=torch.int32, device=dev)

            g = torch.Generator(device=dev).manual_seed(95000 + D + HQ)
            q = torch.randn((B, N, HQ, D), device=dev, dtype=dt, generator=g) * 0.1
            kp = torch.randn((B, HKV, P, D), device=dev, dtype=dt, generator=g) * 0.1
            vp = torch.randn((B, HKV, P, D), device=dev, dtype=dt, generator=g) * 0.1
            kt = torch.randn((B, N, HKV, D), device=dev, dtype=dt, generator=g) * 0.1
            vt = torch.randn((B, N, HKV, D), device=dev, dtype=dt, generator=g) * 0.1
            out = torch.empty_like(q)

            gh_eff = choose_gh(HQ, HKV, 16, max(16, 1 << (D - 1).bit_length()), False)
            anc = build_anc_table_cuda(par_t, dep_t, bq=16, max_anc=max(1, md), ws=ws)
            anc_us = time_kernel_blocks_us(
                lambda: build_anc_table_cuda(par_t, dep_t, bq=16, max_anc=max(1, md), ws=ws),
                warmup=2, n_blocks=5, reps_per_block=8, min_block_ms=1.5,
            )["median_us"]
            keys, bits, lens, _ = build_orig_qattn_meta_dfs_cuda(par_t, dep_t, bq=16, gh=gh_eff, cap=128, ws=ws)
            oq_us = time_kernel_blocks_us(
                lambda: build_orig_qattn_meta_dfs_cuda(par_t, dep_t, bq=16, gh=gh_eff, cap=128, ws=ws),
                warmup=2, n_blocks=5, reps_per_block=8, min_block_ms=1.5,
            )["median_us"]
            sdpa_m = build_sdpa_mask_cuda(par_t, P, ws=ws)
            sdpa_us = time_kernel_blocks_us(
                lambda: build_sdpa_mask_cuda(par_t, P, ws=ws),
                warmup=2, n_blocks=5, reps_per_block=8, min_block_ms=1.5,
            )["median_us"]

            qt_s = q.transpose(1, 2).contiguous()
            kt_s = torch.cat([kp, kt.transpose(1, 2)], dim=2).contiguous()
            vt_s = torch.cat([vp, vt.transpose(1, 2)], dim=2).contiguous()
            sdpa_kw: dict[str, Any] = {"attn_mask": sdpa_m}
            if HQ != HKV:
                sdpa_kw["enable_gqa"] = True

            # Pre-build FlexAttention block mask safely
            flex_ok = True
            flex_err = None
            flex_bm = None
            flex_meta_us = None
            try:
                mask_2d = sdpa_m[:, 0, :, :].contiguous()
                def mask_mod(b, h, q_idx, kv_idx):
                    return mask_2d[b, q_idx, kv_idx]
                flex_bm = create_block_mask(mask_mod, B=B, H=None, Q_LEN=N, KV_LEN=P + N, device=dev)
                flex_meta_us = time_kernel_blocks_us(
                    lambda: create_block_mask(mask_mod, B=B, H=None, Q_LEN=N, KV_LEN=P + N, device=dev),
                    warmup=1, n_blocks=3, reps_per_block=2, min_block_ms=1.5,
                )["median_us"]
                _ = flex_fn(qt_s, kt_s, vt_s, block_mask=flex_bm, enable_gqa=(HQ != HKV))
                torch.cuda.synchronize()
            except Exception as exc:
                torch.cuda.synchronize()
                flex_ok = False
                flex_err = f"{type(exc).__name__}: {exc}"

            specs = [
                ("ours_gw_fused_v3", _grouped_walk_v3_kernel, lambda: grouped_walk_v3(q, kp, vp, kt, vt, par_t, out, scale, fused_prefix=True, max_depth=max(1, md), pref_lens=pl_t), 0.0),
                ("ours_dfs_fused_v3", _dfs_compact_v3_kernel, lambda: dfs_compact_v3(q, kp, vp, kt, vt, dep_t, anc, out, scale, fused_prefix=True, pref_lens=pl_t), anc_us),
                ("ours_orig_qattn_fused_v3", _orig_qattn_v3_kernel, lambda: orig_qattn_v3(q, kp, vp, kt, vt, keys, bits, lens, out, scale, fused_prefix=True, gh=gh_eff, pref_lens=pl_t), oq_us),
                ("rel_sdpa_cuda_mask", None, lambda: F.scaled_dot_product_attention(qt_s, kt_s, vt_s, **sdpa_kw), sdpa_us),
                ("rel_flex", None, lambda: flex_fn(qt_s, kt_s, vt_s, block_mask=flex_bm, enable_gqa=(HQ != HKV)), flex_meta_us or 0.0),
            ]
            idx_order = list(range(len(specs)))
            rng.shuffle(idx_order)

            kmap: dict[str, Any] = {}
            for si in idx_order:
                lbl, jit, fn, mus = specs[si]
                if lbl == "rel_flex" and not flex_ok:
                    kmap[lbl] = {"ok": False, "error": flex_err}
                    continue
                try:
                    fn()
                    torch.cuda.synchronize()
                    sm = _sass_meta(jit) if (jit is not None and session_id == 0) else {}
                    tm = time_kernel_blocks_us(fn, warmup=4, n_blocks=5, reps_per_block=8, min_block_ms=2.0)
                    k1 = tm["median_us"]
                    kmap[lbl] = {
                        "ok": True,
                        "scope1_us": round(k1, 2),
                        "meta_us": round(mus, 2),
                        "scope2_us": round(mus + L * k1, 2),
                        "sass": sm,
                    }
                except Exception as exc:
                    torch.cuda.synchronize()
                    kmap[lbl] = {"ok": False, "error": f"{type(exc).__name__}: {exc}"}

            append_jsonl(out_jsonl, {
                "session_id": session_id, "name": nm, "B": B, "P": P, "N": N,
                "HQ": HQ, "HKV": HKV, "GQA": HQ // HKV, "D": D, "gh_eff": gh_eff,
                "L": L, "kernels": kmap,
            })
            print(
                f"[exp_e s{session_id} {nm}] "
                + " ".join(f"{k}={v.get('scope2_us', 'ERR')}" for k, v in kmap.items()),
                flush=True,
            )
            del q, kp, vp, kt, vt, out, qt_s, kt_s, vt_s
            torch.cuda.empty_cache()

        telem_post = capture_gpu_telemetry()
        meta_payload = {
            "protocol_id": "r8_exp_e_negative_controls_v1",
            "session_id": session_id,
            "seed": SESSION_SEEDS[session_id],
            "smoke": smoke,
            "elapsed_s": round(time.perf_counter() - t_sess0, 2),
            "provenance": provenance_dict(),
            "telemetry_pre": telem_pre,
            "telemetry_post": telem_post,
            "ncu_probe": ncu_probe,
        }
        meta_json.write_text(json.dumps(meta_payload, indent=2) + "\n")
        print(f"[exp_e s{session_id}] DONE in {meta_payload['elapsed_s']:.1f}s", flush=True)
        return meta_payload
    finally:
        try:
            from torch._inductor.async_compile import shutdown_compile_workers
            shutdown_compile_workers()
        except Exception:
            pass


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--session-id", type=int, required=True, choices=[0, 1, 2, 3, 4])
    ap.add_argument("--out-dir", type=str, required=True)
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()
    run_exp_e_session(session_id=args.session_id, out_dir=Path(args.out_dir), smoke=args.smoke)


if __name__ == "__main__":
    main()
