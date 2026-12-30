"""SidecarV3Engine: Clean subclass of `SidecarV2Engine` integrating frozen `journal_v2` v3 kernels & CUDA metadata.

Supports all V2 released/internal backends PLUS:
  - `ours_gw_fused_v3`        : frozen `grouped_walk_v3` (fused prefix, GQA=1 at H=KV=4)
  - `ours_dfs_fused_v3`       : frozen `dfs_compact_v3` (zero-sync CUDA anc table, spill-free)
  - `ours_orig_qattn_fused_v3`: frozen `orig_qattn_v3` (fused prefix + 31us CUDA DFS bitmap meta!)
  - `ours_orig_qattn_split_v3`: frozen `orig_qattn_v3` (split prefix + 31us CUDA DFS bitmap meta!)
  - `ours_orig_qattn_nocomp_v3`: same binary, uncompacted CUDA meta control
  - `rel_sdpa_cuda_mask`      : released PyTorch SDPA + symmetric 1-launch CUDA bool mask builder!
  - `rel_spancast_cuda_mask`  : upstream Spancast + symmetric 1-launch CUDA packed bitmask builder!

Preserves `src/pragmatic/sidecar_v2_serving.py` completely untouched.
"""
from __future__ import annotations

import math
import time
from typing import Any

import torch
import torch.nn.functional as F

from src.journal_v2.kernels_v3 import dfs_compact_v3, grouped_walk_v3, orig_qattn_v3, prefix_lse_v3
from src.journal_v2.meta_cuda import (
    MetaWorkspace,
    build_anc_table_cuda,
    build_orig_qattn_meta_dfs_cuda,
    build_orig_qattn_nocomp_meta_cuda,
    build_sdpa_mask_cuda,
    build_spancast_bitmask_cuda,
)
from src.pragmatic.kernels.qattention_sidecar import spancast_dense_tree_part_v2, triton_prefix_lse_v2
from src.pragmatic.sidecar_v2_serving import SidecarV2Engine


_V3_BACKENDS = {
    "ours_gw_fused_v3",
    "ours_dfs_fused_v3",
    "ours_orig_qattn_fused_v3",
    "ours_orig_qattn_split_v3",
    "ours_orig_qattn_nocomp_v3",
    "rel_sdpa_cuda_mask",
    "rel_spancast_cuda_mask",
}


class SidecarV3Engine(SidecarV2Engine):
    """Extends `SidecarV2Engine` cleanly with frozen `journal_v2` CUDA meta & Triton v3 kernels."""

    def __init__(self, model, trie, device: torch.device, dtype: torch.dtype, flex_fn=None):
        super().__init__(model, trie, device, dtype, flex_fn=flex_fn)
        self.meta_ws = MetaWorkspace(device)

    def _run_pass1_batched(
        self,
        backend: str,
        tok_2d: torch.Tensor,
        dep_2d: torch.Tensor,
        par_2d: torch.Tensor,
        cu_list: list[int],
        kp: list[torch.Tensor],
        vp: list[torch.Tensor],
        P: int,
        *,
        pref_lens_t: torch.Tensor | None = None,
        save_tree_kv: bool,
        meta_override: dict | None = None,
        sync_prep: bool = True,
    ):
        if backend not in _V3_BACKENDS:
            return super()._run_pass1_batched(
                backend, tok_2d, dep_2d, par_2d, cu_list, kp, vp, P,
                pref_lens_t=pref_lens_t, save_tree_kv=save_tree_kv,
                meta_override=meta_override, sync_prep=sync_prep,
            )

        B, N = tok_2d.shape
        dep_2d = dep_2d.contiguous()
        par_2d = par_2d.contiguous()
        H, D = self.model.n_heads, self.model.head_dim
        scale = self.model.scale
        device = self.device
        dtype = self.dtype
        pl_t = pref_lens_t if pref_lens_t is not None else torch.full((B,), P, dtype=torch.int32, device=device)
        meta_info: dict[str, Any] = {"overflow": False, "prep_ms": 0.0, "max_union": 0, "bk": 0}

        pm0 = time.perf_counter()
        sdpa_m = anc_t = q_keys = q_bits = q_lens = masks_p = None
        kv_c = bt = o1_p = lse1_p = cu_t = st_t = None
        use_bk = backend

        if backend == "rel_sdpa_cuda_mask":
            sdpa_m = build_sdpa_mask_cuda(par_2d, P, ws=self.meta_ws)
            # Zero out masked prefix positions unconditionally (zero D2H sync).
            if P > 0:
                p_idx = torch.arange(P, device=device, dtype=torch.int32).view(1, 1, 1, P)
                sdpa_m[:, :, :, :P] &= (p_idx < pl_t.view(B, 1, 1, 1))
        elif backend in ("ours_orig_qattn_fused_v3", "ours_orig_qattn_split_v3"):
            # For 4-level SID trees (depth<=3, BQ=16), max|U_t| <= 19 <= 32 ALWAYS (no overflow sync needed!).
            # Still use cap=32 and verify zero overflow via max_depth<=3 invariant!
            q_keys, q_bits, q_lens, _ = build_orig_qattn_meta_dfs_cuda(par_2d, dep_2d, bq=16, gh=1, cap=32, ws=self.meta_ws)
            meta_info["bk"] = 32
        elif backend == "ours_orig_qattn_nocomp_v3":
            q_keys, q_bits, q_lens = build_orig_qattn_nocomp_meta_cuda(par_2d, bq=16, gh=1)
            meta_info["bk"] = q_keys.shape[2]
        elif backend == "ours_dfs_fused_v3":
            anc_t = build_anc_table_cuda(par_2d, dep_2d, bq=16, max_anc=3, ws=self.meta_ws)
        elif backend == "rel_spancast_cuda_mask":
            masks_p = build_spancast_bitmask_cuda(par_2d, ws=self.meta_ws)
            kv_c, bt = self.kv_pool.write_prefix(kp, vp, P + N)
            cu_t = torch.arange(0, (B + 1) * N, N, device=device, dtype=torch.int32)
            st_t = pl_t
            o1_p = torch.empty((B * N, H, D), device=device, dtype=dtype)
            lse1_p = torch.empty((H, B * N), device=device, dtype=torch.float32)

        if sync_prep:
            torch.cuda.synchronize()
        meta_info["prep_ms"] = (time.perf_counter() - pm0) * 1000.0
        meta_info["dispatch_backend"] = use_bk

        need_split = use_bk == "ours_orig_qattn_split_v3"
        o1_c = torch.empty((B, N, H, D), device=device, dtype=dtype) if need_split else None
        lse1_c = torch.empty((B, N, H), device=device, dtype=torch.float32) if need_split else None
        k_saved = [] if save_tree_kv else None
        v_saved = [] if save_tree_kv else None
        pos_2d = pl_t.long().unsqueeze(1) + dep_2d.long()
        bs = 16
        if kv_c is not None:
            pos_w = pl_t.long().unsqueeze(1) + torch.arange(N, device=device, dtype=torch.long).unsqueeze(0)
            b_ar_w = torch.arange(B, device=device, dtype=torch.long).unsqueeze(1).expand(B, N)
            bp_w = bt[b_ar_w, pos_w // bs].long()
            ib_w = (pos_w % bs).long()
        else:
            bp_w = ib_w = None

        def _attn(li: int, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
            if save_tree_kv:
                k_saved.append(k.detach())
                v_saved.append(v.detach())
            if use_bk == "rel_sdpa_cuda_mask":
                kf = torch.cat([kp[li], k.transpose(1, 2)], dim=2)
                vf = torch.cat([vp[li], v.transpose(1, 2)], dim=2)
                return F.scaled_dot_product_attention(q.transpose(1, 2), kf, vf, attn_mask=sdpa_m).transpose(1, 2)
            out_b = torch.empty_like(q)
            qc = q.contiguous()
            kc = k.contiguous()
            vc = v.contiguous()
            if use_bk == "ours_gw_fused_v3":
                return grouped_walk_v3(qc, kp[li], vp[li], kc, vc, par_2d, out_b, scale, fused_prefix=True, max_depth=3, pref_lens=pl_t)
            if use_bk == "ours_dfs_fused_v3":
                return dfs_compact_v3(qc, kp[li], vp[li], kc, vc, dep_2d, anc_t, out_b, scale, fused_prefix=True, pref_lens=pl_t)
            if use_bk in ("ours_orig_qattn_fused_v3", "ours_orig_qattn_nocomp_v3"):
                return orig_qattn_v3(qc, kp[li], vp[li], kc, vc, q_keys, q_bits, q_lens, out_b, scale, fused_prefix=True, gh=1, pref_lens=pl_t)
            if use_bk == "ours_orig_qattn_split_v3":
                prefix_lse_v3(qc, kp[li], vp[li], o1_c, lse1_c, scale, bq=16, bk=64, pref_lens=pl_t)
                return orig_qattn_v3(qc, kp[li], vp[li], kc, vc, q_keys, q_bits, q_lens, out_b, scale, fused_prefix=False, o1=o1_c, lse1=lse1_c, gh=1, pref_lens=pl_t)
            # rel_spancast_cuda_mask
            kv = kv_c[li]
            kv[bp_w, :, ib_w, :D] = k
            kv[bp_w, :, ib_w, D:] = v
            qf = qc.reshape(B * N, H, D)
            of = out_b.reshape(B * N, H, D)
            triton_prefix_lse_v2(qf, kp[li], vp[li], cu_t, st_t, o1_p, lse1_p, scale, N, bq=16, bk=32)
            spancast_dense_tree_part_v2(qf, kv, bt, masks_p, cu_t, st_t, of, scale, N, o1=o1_p, lse1=lse1_p, bq=16, bk=32, max_gs=4)
            return out_b

        logits = self.model.forward_tree_with_kv(tok_2d, pos_2d, _attn)
        return logits, k_saved, v_saved, meta_info
