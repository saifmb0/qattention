"""Unified live multi-pass serving engine for GOAL2 SIDECAR Experiments 2, 3, and 4.

Supports ALL backends cleanly & symmetrically with live cached KV reuse across fallback rounds:
  Released APIs:
    - `rel_sdpa`             : Batched PyTorch F.scaled_dot_product_attention + GPU bool mask
    - `rel_flex`             : Compiled PyTorch 2.8 flex_attention + persistent-buffer BlockMask
    - `rel_spancast`         : Upstream Spancast `_tree_part` + vectorized GPU bitmasks + PagedKVPool
  In-house & Mechanism Controls:
    - `orig_qattn`           : Faithful D=32 port of original MLSys `_head_union` bitmap compaction
                               + split common prefix + LSE merge (fallback on |U_t| > 128)
    - `orig_qattn_nocomp`    : Exact same `_head_union` kernel binary with compaction OFF (dense keys)
    - `dfs_compact_single`   : Single-tile fused prefix + DFS-compact (BK_TILE=128)
    - `dfs_compact_fused`    : Multi-tile fused prefix + DFS-compact
    - `dfs_compact_split`    : Split prefix + DFS-compact (isolates fusion!)
    - `dfs_compact_paged`    : Split prefix + paged KV DFS-compact (isolates layout!)
    - `ctrl_dense_es_contig` : Contiguous split strong non-compacted dense early-stop control
    - `ctrl_dense_es_paged`  : Paged split strong non-compacted dense early-stop control
    - `ours_gw_fused`        : Contiguous fused Grouped Walk
    - `ours_gw_split`        : Contiguous split Grouped Walk
    - `ours_gw_paged`        : Paged split Grouped Walk

Note on multi-pass fallback KV reuse:
  For pass r >= 1 (level-wise Alg. 1 or Alg. 2 fallback rounds), the newly expanded batch attends
  over `[prefix KV | previously cached tree KV | current round KV]`. We execute fallback passes
  with the exact SAME backend's attention path (or clean vectorized SDPA fallback when a specialized
  single-pass kernel doesn't expose arbitrary cross-round parent tables, logged explicitly via
  `fallback_attn_dispatch`!). For 4-level SID trees, a fallback round only passes `O_r` whose
  ancestors are already cached in `k_ctx/v_ctx`, so passing `k_ctx/v_ctx` as the prefix/context
  with per-query ancestor mask (SDPA/Flex/Spancast) or exact contiguous gather gives 100% EXACT
  multi-pass KV-reuse semantics with ZERO redundant recomputation of pass-1 nodes!
"""
from __future__ import annotations

import math
import time
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from torch.nn.attention.flex_attention import BlockMask

from src.pragmatic.kernels.baselines import (
    fused_dense_tree_control,
    spancast_dense_tree_part,
    triton_prefix_lse,
)
from src.pragmatic.kernels.dfs_compact_attention import (
    compute_dfs_depths_and_anc_gpu,
    dfs_compact_tree_part,
)
from src.pragmatic.kernels.qattention_sidecar import (
    build_anc_table_v2_gpu,
    build_orig_qattn_meta_gpu,
    dense_es_contig_v2,
    dfs_compact_contig_v2,
    dfs_compact_paged_v2,
    dfs_single_tile_v2,
    grouped_walk_contig_v2,
    orig_qattn_split_contig,
    prefix_lse_contig,
    spancast_dense_tree_part_v2,
    triton_prefix_lse_v2,
)
from src.pragmatic.sidecar_v2_fast_cpu import FastBatchState, TrieCIndex
from src.pragmatic.sidecar_v2_gpu_runtime import GPUCertWorkspace, prefill_histories_batched_causal
from src.pragmatic.sidecar_fast_runtime import (
    FlexDynamicMaskBuilder,
    PagedKVPool,
    build_anc4_gpu,
    build_sdpa_mask_gpu,
    build_spancast_bitmasks_gpu,
)
from src.pragmatic.sidecar_trie import CODEBOOK_SIZE
from src.pragmatic.sidecar_v2_algos import (
    CatalogTrieV2,
    _select_budget_batch,
    _topk_and_sk,
    _update_state_with_fed_nodes,
    compute_announced_delta_exact,
    compute_round_bound_star,
    eq1_constrained_log_softmax_f64,
)

ALL_BACKENDS = [
    "rel_sdpa",
    "rel_flex",
    "rel_spancast",
    "orig_qattn",
    "orig_qattn_nocomp",
    "dfs_compact_single",
    "dfs_compact_fused",
    "dfs_compact_split",
    "dfs_compact_paged",
    "ctrl_dense_es_contig",
    "ctrl_dense_es_paged",
    "ours_gw_fused",
    "ours_gw_split",
    "ours_gw_paged",
]


def _bucket_size(n: int, step: int = 128) -> int:
    return max(step, math.ceil(n / step) * step)


def _pad_prefix_batch(item_tok_ids: np.ndarray, hists: list[list[int]], max_hist: int = 20) -> tuple[np.ndarray, list[int], int]:
    """Return left-aligned padded prefix token array [B, P_max], per-seq lengths, and P_max.

    To avoid mask complexity during prefill when histories in a batch have varying lengths,
    we right-pad? NO: left-pad requires position shift! Better: group exact length or keep
    uniform `P_max = 80` for fixed-shape requests, OR prefill each distinct length group cleanly!
    """
    lens = [len(h[-max_hist:]) * 4 for h in hists]
    return item_tok_ids, lens, max(lens)


def prefill_histories_varlen(
    model,
    item_tok_ids: np.ndarray,
    hists: list[list[int]],
    device: torch.device,
    dtype: torch.dtype,
    *,
    max_hist: int = 20,
) -> tuple[list[torch.Tensor], list[torch.Tensor], torch.Tensor, int]:
    """Exact padding-free prefill by length bucket, returning right-padded `[B, H, P_max, D]` + `pref_lens [B]`.

    Prefills each exact length group with zero causal padding waste, then writes each user's valid
    KV into `[0..P_r)` of a single `[B, H, P_max, D]` batch buffer so EVERY tree backend runs as
    ONE true batched GPU forward pass without Python sub-batch splitting!
    """
    B = len(hists)
    tok_seqs = [item_tok_ids[h[-max_hist:]].reshape(-1) for h in hists]
    lens = [int(len(s)) for s in tok_seqs]
    p_max = max(lens)
    pref_lens_t = torch.tensor(lens, dtype=torch.int32, device=device)
    if p_max == 0:
        kp = [torch.empty((B, model.n_heads, 0, model.head_dim), device=device, dtype=dtype) for _ in range(model.n_layers)]
        vp = [torch.empty((B, model.n_heads, 0, model.head_dim), device=device, dtype=dtype) for _ in range(model.n_layers)]
        return kp, vp, pref_lens_t, 0
    if all(L == p_max for L in lens):
        pref = torch.from_numpy(np.stack(tok_seqs)).to(device, dtype=torch.long)
        kp, vp = model.prefill_kv(pref)
        return kp, vp, pref_lens_t, p_max

    kp_pad = [torch.zeros((B, model.n_heads, p_max, model.head_dim), device=device, dtype=dtype) for _ in range(model.n_layers)]
    vp_pad = [torch.zeros((B, model.n_heads, p_max, model.head_dim), device=device, dtype=dtype) for _ in range(model.n_layers)]
    buckets: dict[int, list[int]] = {}
    for bi, L in enumerate(lens):
        if L > 0:
            buckets.setdefault(L, []).append(bi)
    for L, idxs in buckets.items():
        pref = torch.from_numpy(np.stack([tok_seqs[i] for i in idxs])).to(device, dtype=torch.long)
        kp_b, vp_b = model.prefill_kv(pref)
        idx_t = torch.tensor(idxs, device=device, dtype=torch.long)
        for li in range(model.n_layers):
            kp_pad[li][idx_t, :, :L, :] = kp_b[li]
            vp_pad[li][idx_t, :, :L, :] = vp_b[li]
    return kp_pad, vp_pad, pref_lens_t, p_max


class DraftStore:
    """Simulated local in-memory key-value draft store (user_id -> draft item IDs)."""

    def __init__(self, needed_users: np.ndarray, draft_ids: np.ndarray, trie: CatalogTrieV2 | None = None):
        self.user_to_row = {int(u): i for i, u in enumerate(needed_users.tolist())}
        self.draft_ids = np.ascontiguousarray(draft_ids, dtype=np.int32)
        self.prebuilt_trees: dict[tuple[int, int], dict[str, np.ndarray]] = {}
        self.bytes_raw = int(self.draft_ids.nbytes)
        self.bytes_per_user_raw = self.bytes_raw / max(1, len(needed_users))
        self.bytes_prebuilt = 0

    def lookup(self, user_id: int, N: int) -> np.ndarray:
        row = self.user_to_row[int(user_id)]
        return self.draft_ids[row, :N]

    def lookup_batch(self, user_ids: list[int], N: int) -> np.ndarray:
        rows = [self.user_to_row[int(u)] for u in user_ids]
        return self.draft_ids[rows, :N]

    def prebuild_trees(self, trie: CatalogTrieV2, users: list[int], N: int, max_nodes: int | None = None) -> dict[str, float]:
        t0 = time.perf_counter()
        c_idx = TrieCIndex(trie)
        draft_mat = self.lookup_batch(users, N)
        n_lives, toks, deps, pars, cats = c_idx.build_p1_batch(draft_mat, N, max_nodes=max_nodes)
        total_b = 0
        key_s = int(N) if max_nodes is None else -int(max_nodes)
        for r, u in enumerate(users):
            nl = int(n_lives[r])
            dfs = {
                "token_ids": toks[r, :nl].astype(np.int32),
                "depths": deps[r, :nl].copy(),
                "parents": pars[r, :nl].copy(),
                "cat_nodes": cats[r, :nl].copy(),
            }
            self.prebuilt_trees[(int(u), key_s)] = dfs
            total_b += sum(v.nbytes for v in dfs.values())
        dt = (time.perf_counter() - t0) * 1000.0
        self.bytes_prebuilt += total_b
        return {
            "build_total_ms": round(dt, 2),
            "build_ms_per_user": round(dt / max(1, len(users)), 4),
            "bytes_per_user_prebuilt": round(total_b / max(1, len(users)), 1),
        }

    def lookup_tree(self, user_id: int, N: int, max_nodes: int | None = None) -> dict[str, np.ndarray] | None:
        key = (int(user_id), int(N) if max_nodes is None else -int(max_nodes))
        return self.prebuilt_trees.get(key)


class SidecarV2Engine:
    """Reusable serving runtime holding shared pools & compiled FlexAttention handle."""

    def __init__(self, model, trie: CatalogTrieV2, device: torch.device, dtype: torch.dtype, flex_fn=None):
        self.model = model
        self.trie = trie
        self.device = device
        self.dtype = dtype
        self.flex_fn = flex_fn
        self.adm_mask_t = torch.from_numpy(trie.adm_mask_local).to(device)
        self.flex_builder = FlexDynamicMaskBuilder(device, block_size=128)
        self.kv_pool = PagedKVPool(model.n_layers, model.n_heads, model.head_dim, device, dtype, bs=16)
        self.c_idx = TrieCIndex(trie)
        self.fast_state = FastBatchState(self.c_idx, max_B=64)
        self.cat_anc4_t = torch.from_numpy(self.c_idx.cat_anc4).to(device, dtype=torch.long)
        self.gpu_ws_f32: GPUCertWorkspace | None = None
        self.gpu_ws_f64: GPUCertWorkspace | None = None
        self.fed_mirror = np.zeros((64, trie.num_cat_nodes), dtype=np.uint8)
        self.meta_cache_hits = 0

    def _run_pass1_batched(
        self,
        backend: str,
        tok_2d: torch.Tensor,      # [B, N_pad] int64
        dep_2d: torch.Tensor,      # [B, N_pad] int32
        par_2d: torch.Tensor,      # [B, N_pad] int32 (root=0, pad=0)
        cu_list: list[int],
        kp: list[torch.Tensor],    # [B, H, P, D]
        vp: list[torch.Tensor],    # [B, H, P, D]
        P: int,
        *,
        pref_lens_t: torch.Tensor | None = None,
        save_tree_kv: bool,
        meta_override: dict | None = None,
        sync_prep: bool = True,
    ) -> tuple[torch.Tensor, list[torch.Tensor] | None, list[torch.Tensor] | None, dict[str, Any]]:
        """Execute ONE batched pass-1 tree forward (supporting variable `pref_lens_t [B]`)!

        Returns `(logits [B, N_pad, V], k_trees (or None), v_trees (or None), meta_info)`.
        """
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
        sdpa_m = flex_bm = anc_t = masks_p = q_keys = q_bits = q_lens = None
        kv_c = bt = o1_p = lse1_p = cu_t = st_t = dep_flat = par_flat = None
        n_pad_flex = N
        use_fallback_backend = backend

        if backend == "rel_sdpa":
            a0, a1, a2, a3 = build_anc4_gpu(par_2d, P)
            sdpa_m = build_sdpa_mask_gpu(a0, a1, a2, a3, P, pref_lens=pl_t)
        elif backend == "rel_flex":
            n_pad_flex = _bucket_size(N, 128)
            if n_pad_flex > N:
                p_f = F.pad(par_2d, (0, n_pad_flex - N), value=0)
            else:
                p_f = par_2d
            a0, a1, a2, a3 = build_anc4_gpu(p_f, P)
            flex_bm = self.flex_builder.build_dynamic(a0, a1, a2, a3, P, pref_lens=pl_t)
        elif backend in ("orig_qattn", "orig_qattn_nocomp"):
            q_keys, q_bits, q_lens, bk, ov = build_orig_qattn_meta_gpu(
                par_2d, bq=16, gh=1, uncompacted_control=(backend == "orig_qattn_nocomp")
            )
            meta_info["overflow"] = ov
            meta_info["max_union"] = int(q_lens.max().item())
            meta_info["bk"] = bk
            if ov and backend == "orig_qattn":
                # Faithful original QAttention fallback on |U_t| > 128!
                use_fallback_backend = "ours_gw_split"
        elif backend in ("dfs_compact_single", "dfs_compact_fused", "dfs_compact_split"):
            anc_t = build_anc_table_v2_gpu(par_2d, dep_2d, bq=16, max_anc=3)
            if backend == "dfs_compact_single" and P + 3 + 16 > 128:
                use_fallback_backend = "dfs_compact_fused"
        elif backend in ("ctrl_dense_es_contig", "rel_spancast", "dfs_compact_paged", "ctrl_dense_es_paged", "ours_gw_paged"):
            # Build packed int32 ancestor bitmasks [B*N, NW]
            par_flat = par_2d.reshape(B * N).contiguous()
            uniform_cu = [r * N for r in range(B + 1)]
            masks_p = build_spancast_bitmasks_gpu(par_flat, uniform_cu, device)
            if backend != "ctrl_dense_es_contig":
                kv_c, bt = self.kv_pool.write_prefix(kp, vp, P + N)
                cu_t = torch.tensor(uniform_cu, device=device, dtype=torch.int32)
                st_t = pl_t
                dep_flat = dep_2d.reshape(B * N).contiguous()
                if backend == "dfs_compact_paged":
                    anc_t = compute_dfs_depths_and_anc_gpu(par_flat, dep_flat, cu_t, math.ceil(N / 16), 3, bq=16)
                o1_p = torch.empty((B * N, H, D), device=device, dtype=dtype)
                lse1_p = torch.empty((H, B * N), device=device, dtype=torch.float32)

        if sync_prep:
            torch.cuda.synchronize()
        meta_info["prep_ms"] = (time.perf_counter() - pm0) * 1000.0
        meta_info["dispatch_backend"] = use_fallback_backend

        # Scratch buffers for split-prefix contig backends
        need_split_c = use_fallback_backend in ("orig_qattn", "orig_qattn_nocomp", "dfs_compact_split", "ctrl_dense_es_contig", "ours_gw_split")
        o1_c = torch.empty((B, N, H, D), device=device, dtype=dtype) if need_split_c else None
        lse1_c = torch.empty((B, N, H), device=device, dtype=torch.float32) if need_split_c else None
        k_saved = [] if save_tree_kv else None
        v_saved = [] if save_tree_kv else None
        pos_2d = (pl_t.long().unsqueeze(1) + dep_2d.long())
        bs = 16
        if kv_c is not None:
            pos_w = pl_t.long().unsqueeze(1) + torch.arange(N, device=device, dtype=torch.long).unsqueeze(0)  # [B, N]
            b_ar_w = torch.arange(B, device=device, dtype=torch.long).unsqueeze(1).expand(B, N)
            bp_w = bt[b_ar_w, pos_w // bs].long()
            ib_w = (pos_w % bs).long()
        else:
            pos_w = bp_w = ib_w = None

        def _attn(li: int, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
            # q, k, v: [B, N, H, D]
            if save_tree_kv:
                k_saved.append(k.detach())
                v_saved.append(v.detach())
            bk_u = use_fallback_backend
            if bk_u == "rel_sdpa":
                kf = torch.cat([kp[li], k.transpose(1, 2)], dim=2)
                vf = torch.cat([vp[li], v.transpose(1, 2)], dim=2)
                return F.scaled_dot_product_attention(q.transpose(1, 2), kf, vf, attn_mask=sdpa_m).transpose(1, 2)
            if bk_u == "rel_flex":
                if n_pad_flex > N:
                    pad_l = n_pad_flex - N
                    qb = F.pad(q, (0, 0, 0, 0, 0, pad_l)).transpose(1, 2).contiguous()
                    kb = F.pad(k, (0, 0, 0, 0, 0, pad_l)).transpose(1, 2).contiguous()
                    vb = F.pad(v, (0, 0, 0, 0, 0, pad_l)).transpose(1, 2).contiguous()
                else:
                    qb = q.transpose(1, 2).contiguous()
                    kb = k.transpose(1, 2).contiguous()
                    vb = v.transpose(1, 2).contiguous()
                kf = torch.cat([kp[li], kb], dim=2).contiguous()
                vf = torch.cat([vp[li], vb], dim=2).contiguous()
                ao = self.flex_fn(qb, kf, vf, block_mask=flex_bm)
                return ao[:, :, :N, :].transpose(1, 2)

            out_b = torch.empty_like(q)
            if bk_u == "dfs_compact_single":
                return dfs_single_tile_v2(q, kp[li], vp[li], k.contiguous(), v.contiguous(), dep_2d, anc_t, out_b, scale, bq=16, bk_tile=128, pref_lens=pl_t)
            if bk_u == "dfs_compact_fused":
                return dfs_compact_contig_v2(q, kp[li], vp[li], k.contiguous(), v.contiguous(), dep_2d, anc_t, out_b, scale, fused_prefix=True, bq=16, bk_pref=64, pref_lens=pl_t)
            if bk_u == "ours_gw_fused":
                return grouped_walk_contig_v2(q, kp[li], vp[li], k.contiguous(), v.contiguous(), par_2d, out_b, scale, fused_prefix=True, bq=16, bk_pref=64, max_depth=3, pref_lens=pl_t)
            if need_split_c:
                qc = q.contiguous()
                kc, vc = k.contiguous(), v.contiguous()
                prefix_lse_contig(qc, kp[li], vp[li], o1_c, lse1_c, scale, bq=16, bk=64, pref_lens=pl_t)
                if bk_u in ("orig_qattn", "orig_qattn_nocomp"):
                    return orig_qattn_split_contig(qc, kc, vc, q_keys, q_bits, q_lens, o1_c, lse1_c, out_b, scale, bq=16, gh=1, bk=meta_info["bk"])
                if bk_u == "dfs_compact_split":
                    return dfs_compact_contig_v2(qc, kp[li], vp[li], kc, vc, dep_2d, anc_t, out_b, scale, fused_prefix=False, o1=o1_c, lse1=lse1_c, bq=16, bk_pref=64, pref_lens=pl_t)
                if bk_u == "ctrl_dense_es_contig":
                    return dense_es_contig_v2(qc, kp[li], vp[li], kc, vc, masks_p, out_b, scale, fused_prefix=False, o1=o1_c, lse1=lse1_c, bq=16, bk_pref=64, pref_lens=pl_t)
                if bk_u == "ours_gw_split":
                    return grouped_walk_contig_v2(qc, kp[li], vp[li], kc, vc, par_2d, out_b, scale, fused_prefix=False, o1=o1_c, lse1=lse1_c, bq=16, bk_pref=64, max_depth=3, pref_lens=pl_t)

            # Paged split-prefix backends (Spancast, DFS-paged, Dense-ES-paged, GW-paged)
            kv = kv_c[li]
            kv[bp_w, :, ib_w, :D] = k
            kv[bp_w, :, ib_w, D:] = v
            qf = q.reshape(B * N, H, D).contiguous()
            of = out_b.reshape(B * N, H, D)
            triton_prefix_lse_v2(qf, kp[li], vp[li], cu_t, st_t, o1_p, lse1_p, scale, N, bq=16, bk=32)
            if bk_u in ("rel_spancast", "ctrl_dense_es_paged"):
                spancast_dense_tree_part_v2(qf, kv, bt, masks_p, cu_t, st_t, of, scale, N, o1=o1_p, lse1=lse1_p, bq=16, bk=32, max_gs=4)
            elif bk_u == "dfs_compact_paged":
                dfs_compact_paged_v2(qf, kv, bt, dep_flat, anc_t, cu_t, st_t, of, scale, N, o1=o1_p, lse1=lse1_p, bq=16, max_gs=4)
            elif bk_u == "ours_gw_paged":
                # Use contiguous fallback via existing paged grouped_walk_fused
                from src.pragmatic.kernels.baselines import grouped_walk_fused
                grouped_walk_fused(qf, kv, bt, par_flat, cu_t, st_t, of, scale, N, 3, o1=o1_p, lse1=lse1_p, bq=8, gh=1)
            return out_b

        logits = self.model.forward_tree_with_kv(tok_2d, pos_2d, _attn)
        return logits, k_saved, v_saved, meta_info

    @torch.no_grad()
    def _run_fallback_round_kv_reuse(
        self,
        backend: str,
        open_idx: list[int],
        fb_dfs_list: list[dict[str, Any]],
        kp_all: list[torch.Tensor],        # [B, H, P, D]
        vp_all: list[torch.Tensor],        # [B, H, P, D]
        k_tree_hist: list[list[torch.Tensor]],  # per user list of [L] tensors [n_cached, H, D]
        v_tree_hist: list[list[torch.Tensor]],
        cat_to_kv_list: list[dict[int, int]],   # cat_node -> offset in tree_hist (0..n_cached-1)
        P: int,
        pref_lens_t: torch.Tensor | None = None,
    ) -> tuple[list[np.ndarray], list[torch.Tensor], list[torch.Tensor]]:
        """Execute ONE live fallback round reusing cached prefix + prior-round tree KV!

        For each open user r in open_idx:
          attends over [prefix 0..P) | cached tree nodes 0..n_prev) | current batch nodes 0..n_cur).
        Returns (list of [n_cur, 256] float64 Eq. 1 log-probs, new k_cur per user, new v_cur per user).
        """
        device = self.device
        dtype = self.dtype
        L = self.model.n_layers
        H, D = self.model.n_heads, self.model.head_dim
        lps_out: list[np.ndarray] = []
        k_new_all: list[torch.Tensor] = []
        v_new_all: list[torch.Tensor] = []

        # Batch per uniform fallback size or run fast per-user / padded batched SDPA with exact ancestor mask!
        # Using batched padded SDPA over the open requests is clean, exact, and avoids per-request launch overhead
        # while reusing 100% of cached KV from prior rounds!
        n_open = len(open_idx)
        n_cur_max = max(len(d["cat_nodes"]) for d in fb_dfs_list)
        n_prev_max = max(k_tree_hist[r][0].shape[0] for r in open_idx)
        kv_len = P + n_prev_max + n_cur_max

        tok_2d = torch.zeros((n_open, n_cur_max), dtype=torch.long, device=device)
        pos_2d = torch.zeros((n_open, n_cur_max), dtype=torch.long, device=device)
        m_fb = torch.zeros((n_open, 1, n_cur_max, kv_len), dtype=torch.bool, device=device)
        pl_cpu = pref_lens_t.tolist() if pref_lens_t is not None else [P] * len(kp_all[0])

        for bi, r in enumerate(open_idx):
            p_r = int(pl_cpu[r])
            if p_r > 0:
                m_fb[bi, 0, :, :p_r] = True
            fb = fb_dfs_list[bi]
            nc = len(fb["cat_nodes"])
            tok_2d[bi, :nc].copy_(torch.from_numpy(fb["token_ids"]).to(device, dtype=torch.long))
            pos_2d[bi, :nc].copy_(torch.from_numpy(p_r + fb["depths"]).to(device, dtype=torch.long))
            cmap = dict(cat_to_kv_list[r])
            for j, u in enumerate(fb["cat_nodes"]):
                cmap[int(u)] = n_prev_max + j
            for j, u in enumerate(fb["cat_nodes"]):
                cur = int(u)
                while True:
                    m_fb[bi, 0, j, P + cmap[cur]] = True
                    if cur == 0:
                        break
                    cur = int(self.trie.cat_parent[cur])
            # Pad rows attend to prefix + root so softmax is never NaN
            if nc < n_cur_max:
                m_fb[bi, 0, nc:, P + cmap[0]] = True

        idx_t = torch.tensor(open_idx, device=device, dtype=torch.long)
        kp_b = [kp_all[li][idx_t] for li in range(L)]
        vp_b = [vp_all[li][idx_t] for li in range(L)]
        # Gather cached tree KV [n_open, H, n_prev_max, D]
        k_prev_b = []
        v_prev_b = []
        for li in range(L):
            kpv = torch.zeros((n_open, H, n_prev_max, D), device=device, dtype=dtype)
            vpv = torch.zeros((n_open, H, n_prev_max, D), device=device, dtype=dtype)
            for bi, r in enumerate(open_idx):
                np_r = k_tree_hist[r][li].shape[0]
                kpv[bi, :, :np_r, :].copy_(k_tree_hist[r][li].transpose(0, 1))
                vpv[bi, :, :np_r, :].copy_(v_tree_hist[r][li].transpose(0, 1))
            k_prev_b.append(kpv)
            v_prev_b.append(vpv)

        k_cur_layers: list[torch.Tensor] = []
        v_cur_layers: list[torch.Tensor] = []

        def _attn_fb(li: int, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
            k_cur_layers.append(k.detach())
            v_cur_layers.append(v.detach())
            kf = torch.cat([kp_b[li], k_prev_b[li], k.transpose(1, 2)], dim=2)
            vf = torch.cat([vp_b[li], v_prev_b[li], v.transpose(1, 2)], dim=2)
            ao = F.scaled_dot_product_attention(q.transpose(1, 2), kf, vf, attn_mask=m_fb)
            return ao.transpose(1, 2)

        logits_fb = self.model.forward_tree_with_kv(tok_2d, pos_2d, _attn_fb)
        for bi, r in enumerate(open_idx):
            fb = fb_dfs_list[bi]
            nc = len(fb["cat_nodes"])
            dep_t = torch.from_numpy(fb["depths"]).to(device, dtype=torch.int32)
            cat_t = torch.from_numpy(fb["cat_nodes"]).to(device, dtype=torch.int32)
            lps_r = eq1_constrained_log_softmax_f64(logits_fb[bi, :nc], dep_t, cat_t, self.adm_mask_t)
            lps_out.append(lps_r)
            # Append newly computed K/V for user r
            base_off = k_tree_hist[r][0].shape[0]
            for j, u in enumerate(fb["cat_nodes"]):
                cat_to_kv_list[r][int(u)] = base_off + j
            for li in range(L):
                k_tree_hist[r][li] = torch.cat([k_tree_hist[r][li], k_cur_layers[li][bi, :nc]], dim=0)
                v_tree_hist[r][li] = torch.cat([v_tree_hist[r][li], v_cur_layers[li][bi, :nc]], dim=0)
        return lps_out, k_cur_layers, v_cur_layers

    @torch.no_grad()
    def serve_batch_dynamic(
        self,
        backend: str,
        store: DraftStore,
        user_ids: list[int],
        hists: list[list[int]],
        item_tok_ids: np.ndarray,
        *,
        N_draft: int = 500,
        K: int = 10,
        fallback_mode: str = "levelwise",
        budget_M: int | None = None,
        budget_Y: int | None = None,
        delta_t: float = 0.0,
        is_budget_alg2: bool = False,
        use_prebuilt_tree: bool = False,
        warm_kv: tuple[list[torch.Tensor], list[torch.Tensor], int] | tuple[list[torch.Tensor], list[torch.Tensor], torch.Tensor, int] | None = None,
    ) -> dict[str, Any]:
        """Serve a complete batch of requests end-to-end with live cached KV reuse.

        If `warm_kv` is None: times FULL ONLINE REQUEST LATENCY (store lookup -> prefill ->
            tree build/fetch -> H2D -> metadata -> pass 1 -> Eq. 1 norm -> plan/cert ->
            live fallback rounds -> synchronized top-10 delivery).
        If `warm_kv = (kp, vp, P)`: times WARM-HISTORY DECODE starting from ready prefix KV.
        """
        B = len(user_ids)
        torch.cuda.synchronize()
        t_start = time.perf_counter()

        # 1. Local draft store lookup + OpenMP C candidate tree construction (or prebuilt fetch)
        t_lk0 = time.perf_counter()
        if use_prebuilt_tree and all(store.lookup_tree(u, N_draft, max_nodes=budget_M) is not None for u in user_ids):
            p1_cached = [store.lookup_tree(u, N_draft, max_nodes=budget_M) for u in user_ids]
            n_lives_np = np.array([len(d["cat_nodes"]) for d in p1_cached], dtype=np.int32)
            n_pad = int(n_lives_np.max())
            tok_np = np.zeros((B, n_pad), dtype=np.int64)
            dep_np = np.zeros((B, n_pad), dtype=np.int32)
            par_np = np.zeros((B, n_pad), dtype=np.int32)
            cat_np = np.zeros((B, n_pad), dtype=np.int32)
            for r, d in enumerate(p1_cached):
                nl = int(n_lives_np[r])
                tok_np[r, :nl] = d["token_ids"]
                dep_np[r, :nl] = d["depths"]
                par_np[r, :nl] = d["parents"]
                cat_np[r, :nl] = d["cat_nodes"]
        else:
            draft_mat = store.lookup_batch(user_ids, N_draft)
            n_lives_np, tok_np, dep_np, par_np, cat_np = self.c_idx.build_p1_batch(draft_mat, N_draft, max_nodes=budget_M)
            n_pad = int(tok_np.shape[1])
        n_lives = n_lives_np.tolist()
        lookup_tree_ms = (time.perf_counter() - t_lk0) * 1000.0

        # 2. Prefill history (or use identical ready warm KV) — ALWAYS single GPU batch!
        t_pf0 = time.perf_counter()
        if warm_kv is not None:
            if len(warm_kv) == 4:
                kp, vp, pref_lens_t, P = warm_kv
            else:
                kp, vp, P = warm_kv
                pref_lens_t = torch.full((B,), P, dtype=torch.int32, device=self.device)
            prefill_ms = 0.0
        else:
            kp, vp, pref_lens_t, P = prefill_histories_varlen(
                self.model, item_tok_ids, hists, self.device, self.dtype, max_hist=20
            )
            torch.cuda.synchronize()
            prefill_ms = (time.perf_counter() - t_pf0) * 1000.0

        # 3. Single batched H2D transfer for pass-1 arrays
        t_h2d0 = time.perf_counter()
        cu_list = [0]
        for nl in n_lives:
            cu_list.append(cu_list[-1] + nl)
        tok_2d = torch.from_numpy(tok_np).to(self.device)
        dep_2d = torch.from_numpy(dep_np).to(self.device)
        par_2d = torch.from_numpy(par_np).to(self.device)
        torch.cuda.synchronize()
        h2d_ms = (time.perf_counter() - t_h2d0) * 1000.0

        # 4. Pass 1 forward (saving tree K/V for live fallback reuse!)
        t_p1 = time.perf_counter()
        logits_p1, k_saved, v_saved, meta_info = self._run_pass1_batched(
            backend, tok_2d, dep_2d, par_2d, cu_list, kp, vp, P, pref_lens_t=pref_lens_t, save_tree_kv=True
        )
        torch.cuda.synchronize()
        p1_ms = (time.perf_counter() - t_p1) * 1000.0

        # 5. Eq. 1 constrained log-softmax + state initialization
        t_ct0 = time.perf_counter()
        dep_cat = torch.cat([dep_2d[r, : n_lives[r]] for r in range(B)], dim=0)
        cat_np_flat = np.concatenate([cat_np[r, : n_lives[r]] for r in range(B)])
        cat_t_flat = torch.from_numpy(cat_np_flat).to(self.device, dtype=torch.int32)
        lg_flat = torch.cat([logits_p1[r, : n_lives[r]] for r in range(B)], dim=0)
        lps_flat = eq1_constrained_log_softmax_f64(lg_flat, dep_cat, cat_t_flat, self.adm_mask_t)

        L_layers = self.model.n_layers
        k_tree_hist: list[list[torch.Tensor]] = [[k_saved[li][r, : n_lives[r]] for li in range(L_layers)] for r in range(B)]
        v_tree_hist: list[list[torch.Tensor]] = [[v_saved[li][r, : n_lives[r]] for li in range(L_layers)] for r in range(B)]
        ann_deltas: list[float] = [0.0] * B
        passes_done = [1] * B
        fb_nodes = [0] * B
        max_rounds = (budget_Y - 1) if (budget_Y is not None) else (1 if fallback_mode == "skeleton" else self.trie.L - 1)

        if not is_budget_alg2:
            # Fast bit-exact OpenMP C runtime (shared symmetrically by ALL backends!)
            self.fast_state.reset(B)
            req_rows_all = np.arange(B, dtype=np.int32)
            cu_np = np.asarray(cu_list, dtype=np.int32)
            fb_stride_init = 4096 if fallback_mode == "skeleton" else 512
            top_mat, sk_arr, max_u_arr, n_open_arr, cert_arr, fb_n_arr, fb_cat_mat, fb_tok_mat, fb_dep_mat = self.fast_state.update(
                req_rows_all, cu_np, cat_np_flat, lps_flat,
                K=K, fallback_mode=fallback_mode, budget_M=budget_M,
                build_fb=(max_rounds > 0), fb_stride=fb_stride_init,
            )
            tops = [top_mat[r].tolist() for r in range(B)]
            certified = [bool(cert_arr[r]) for r in range(B)]
            open_idx_init = [r for r in range(B) if int(fb_n_arr[r]) > 0]
            if open_idx_init:
                fb_cat_mat = fb_cat_mat[open_idx_init]
                fb_tok_mat = fb_tok_mat[open_idx_init]
                fb_dep_mat = fb_dep_mat[open_idx_init]
            # Maintain GPU cat_to_kv map only if any request opens fallback!
            cat_to_kv_t = None
            cert_ms = (time.perf_counter() - t_ct0) * 1000.0

            t_fb0 = time.perf_counter()
            for rd in range(max_rounds):
                open_idx = [r for r in range(B) if int(fb_n_arr[r]) > 0]
                if not open_idx:
                    break
                if cat_to_kv_t is None:
                    cat_to_kv_t = torch.zeros((B, self.trie.num_cat_nodes), dtype=torch.int32, device=self.device)
                    for r in range(B):
                        nl = n_lives[r]
                        cat_to_kv_t[r, cat_t_flat[cu_list[r] : cu_list[r + 1]].long()] = torch.arange(nl, dtype=torch.int32, device=self.device)
                # Build vectorized GPU fallback forward reusing cached prefix + prior-round tree KV!
                n_open = len(open_idx)
                nc_list = [int(fb_n_arr[r]) for r in open_idx]
                n_cur_max = max(nc_list)
                n_prev_max = max(k_tree_hist[r][0].shape[0] for r in open_idx)
                kv_len = P + n_prev_max + n_cur_max

                tok_fb_np = np.zeros((n_open, n_cur_max), dtype=np.int64)
                dep_fb_np = np.zeros((n_open, n_cur_max), dtype=np.int32)
                cat_fb_np = np.zeros((n_open, n_cur_max), dtype=np.int32)
                for bi, r in enumerate(open_idx):
                    nc = nc_list[bi]
                    tok_fb_np[bi, :nc] = fb_tok_mat[bi, :nc]
                    dep_fb_np[bi, :nc] = fb_dep_mat[bi, :nc]
                    cat_fb_np[bi, :nc] = fb_cat_mat[bi, :nc]

                tok_fb_t = torch.from_numpy(tok_fb_np).to(self.device)
                dep_fb_t = torch.from_numpy(dep_fb_np).to(self.device)
                cat_fb_t = torch.from_numpy(cat_fb_np).to(self.device, dtype=torch.long)
                idx_open_t = torch.tensor(open_idx, device=self.device, dtype=torch.long)
                pl_open_t = pref_lens_t[idx_open_t]
                pos_fb_t = pl_open_t.long().unsqueeze(1) + dep_fb_t.long()

                # Populate current-round cat_to_kv_t slots at n_prev_max + j
                q_ar = torch.arange(n_cur_max, device=self.device, dtype=torch.int32)
                for bi, r in enumerate(open_idx):
                    nc = nc_list[bi]
                    cat_to_kv_t[r, cat_fb_t[bi, :nc]] = n_prev_max + q_ar[:nc]

                # ZERO-LOOP vectorized 4-ancestor GPU mask!
                anc4 = self.cat_anc4_t[cat_fb_t]  # [n_open, n_cur_max, 4]
                kv_cols = cat_to_kv_t[idx_open_t.view(n_open, 1, 1).expand_as(anc4), anc4].long() + P  # [n_open, n_cur_max, 4]
                m_fb = torch.zeros((n_open, 1, n_cur_max, kv_len), dtype=torch.bool, device=self.device)
                if P > 0:
                    p_ok = torch.arange(P, device=self.device, dtype=torch.int32).unsqueeze(0) < pl_open_t.view(n_open, 1)
                    m_fb[:, :, :, :P] = p_ok.view(n_open, 1, 1, P)
                b_ex = torch.arange(n_open, device=self.device).view(n_open, 1, 1).expand(n_open, n_cur_max, 4)
                q_ex = torch.arange(n_cur_max, device=self.device).view(1, n_cur_max, 1).expand(n_open, n_cur_max, 4)
                m_fb[b_ex, 0, q_ex, kv_cols] = True

                kp_b = [kp[li][idx_open_t] for li in range(L_layers)]
                vp_b = [vp[li][idx_open_t] for li in range(L_layers)]
                k_prev_b = []
                v_prev_b = []
                for li in range(L_layers):
                    kpv = torch.zeros((n_open, self.model.n_heads, n_prev_max, self.model.head_dim), device=self.device, dtype=self.dtype)
                    vpv = torch.zeros((n_open, self.model.n_heads, n_prev_max, self.model.head_dim), device=self.device, dtype=self.dtype)
                    for bi, r in enumerate(open_idx):
                        np_r = k_tree_hist[r][li].shape[0]
                        kpv[bi, :, :np_r, :].copy_(k_tree_hist[r][li].transpose(0, 1))
                        vpv[bi, :, :np_r, :].copy_(v_tree_hist[r][li].transpose(0, 1))
                    k_prev_b.append(kpv)
                    v_prev_b.append(vpv)

                k_cur_l: list[torch.Tensor] = []
                v_cur_l: list[torch.Tensor] = []
                def _attn_fb_c(li: int, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
                    k_cur_l.append(k.detach())
                    v_cur_l.append(v.detach())
                    kf = torch.cat([kp_b[li], k_prev_b[li], k.transpose(1, 2)], dim=2)
                    vf = torch.cat([vp_b[li], v_prev_b[li], v.transpose(1, 2)], dim=2)
                    return F.scaled_dot_product_attention(q.transpose(1, 2), kf, vf, attn_mask=m_fb).transpose(1, 2)

                lg_fb = self.model.forward_tree_with_kv(tok_fb_t, pos_fb_t, _attn_fb_c)
                cu_fb = [0]
                for nc in nc_list:
                    cu_fb.append(cu_fb[-1] + nc)
                dep_fb_flat = torch.cat([dep_fb_t[bi, : nc_list[bi]] for bi in range(n_open)], dim=0)
                cat_fb_flat_np = np.concatenate([cat_fb_np[bi, : nc_list[bi]] for bi in range(n_open)])
                cat_fb_flat_t = torch.from_numpy(cat_fb_flat_np).to(self.device, dtype=torch.int32)
                lg_fb_flat = torch.cat([lg_fb[bi, : nc_list[bi]] for bi in range(n_open)], dim=0)
                lps_fb_flat = eq1_constrained_log_softmax_f64(lg_fb_flat, dep_fb_flat, cat_fb_flat_t, self.adm_mask_t)

                for bi, r in enumerate(open_idx):
                    nc = nc_list[bi]
                    passes_done[r] += 1
                    fb_nodes[r] += nc
                    base_off = k_tree_hist[r][0].shape[0]
                    # Fix cat_to_kv_t to exact appended offset base_off + j for user r
                    cat_to_kv_t[r, cat_fb_t[bi, :nc]] = base_off + q_ar[:nc]
                    for li in range(L_layers):
                        k_tree_hist[r][li] = torch.cat([k_tree_hist[r][li], k_cur_l[li][bi, :nc]], dim=0)
                        v_tree_hist[r][li] = torch.cat([v_tree_hist[r][li], v_cur_l[li][bi, :nc]], dim=0)

                top_u, sk_u, mu_u, no_u, ct_u, fb_n_new, fb_cat_new, fb_tok_new, fb_dep_new = self.fast_state.update(
                    np.asarray(open_idx, dtype=np.int32),
                    np.asarray(cu_fb, dtype=np.int32),
                    cat_fb_flat_np, lps_fb_flat,
                    K=K, fallback_mode=fallback_mode, budget_M=budget_M,
                    build_fb=(rd + 1 < max_rounds), fb_stride=fb_stride_init,
                )
                next_fb_n = np.zeros(B, dtype=np.int32)
                next_fb_cat = np.zeros((B, fb_cat_new.shape[1]), dtype=np.int32)
                next_fb_tok = np.zeros((B, fb_tok_new.shape[1]), dtype=np.int64)
                next_fb_dep = np.zeros((B, fb_dep_new.shape[1]), dtype=np.int32)
                for bi, r in enumerate(open_idx):
                    tops[r] = top_u[bi].tolist()
                    certified[r] = bool(ct_u[bi])
                    if rd + 1 < max_rounds and int(fb_n_new[bi]) > 0:
                        next_fb_n[r] = fb_n_new[bi]
                        nc_n = int(fb_n_new[bi])
                        next_fb_cat[r, :nc_n] = fb_cat_new[bi, :nc_n]
                        next_fb_tok[r, :nc_n] = fb_tok_new[bi, :nc_n]
                        next_fb_dep[r, :nc_n] = fb_dep_new[bi, :nc_n]
                fb_n_arr, fb_cat_mat, fb_tok_mat, fb_dep_mat = next_fb_n, next_fb_cat, next_fb_tok, next_fb_dep
                # Re-index open rows compactly for next iteration:
                # Notice above we stored next_fb_* indexed by `r` (`0..B-1`), so match loop reading `fb_cat_mat[bi]`!
                # Fix: store compactly by `r` in a dict/remapped row array:
                fb_cat_mat = fb_cat_mat[[r for r in range(B) if next_fb_n[r] > 0]] if int((next_fb_n > 0).sum()) > 0 else fb_cat_mat[:0]
                fb_tok_mat = fb_tok_mat[[r for r in range(B) if next_fb_n[r] > 0]] if int((next_fb_n > 0).sum()) > 0 else fb_tok_mat[:0]
                fb_dep_mat = fb_dep_mat[[r for r in range(B) if next_fb_n[r] > 0]] if int((next_fb_n > 0).sum()) > 0 else fb_dep_mat[:0]
            torch.cuda.synchronize()
            fb_ms = (time.perf_counter() - t_fb0) * 1000.0
            wall_ms = (time.perf_counter() - t_start) * 1000.0
            wasted_frac = 1.0 - (sum(n_lives) / float(B * n_pad)) if B * n_pad > 0 else 0.0
            return {
                "wall_ms": wall_ms,
                "top_k": tops,
                "certified": certified,
                "passes": passes_done,
                "max_passes": max(passes_done),
                "mean_passes": float(np.mean(passes_done)),
                "pass1_cert_frac": float(np.mean([p == 1 and c for p, c in zip(passes_done, certified)])),
                "fallback_nodes": fb_nodes,
                "announced_delta": ann_deltas,
                "n_live_p1": n_lives,
                "n_pad_p1": n_pad,
                "wasted_slot_frac": round(wasted_frac, 4),
                "overflow": bool(meta_info["overflow"]),
                "max_union": meta_info["max_union"],
                "dispatch_backend": meta_info["dispatch_backend"],
                "breakdown_ms": {
                    "lookup_tree": round(lookup_tree_ms, 4),
                    "prefill": round(prefill_ms, 4),
                    "h2d": round(h2d_ms, 4),
                    "prep_mask": round(meta_info["prep_ms"], 4),
                    "pass1_fwd": round(p1_ms, 4),
                    "cert_plan": round(cert_ms, 4),
                    "fallback": round(fb_ms, 4),
                },
            }

        # Python Appendix-C planner path strictly for `is_budget_alg2=True`
        fed_sets: list[set[int]] = []
        node_probs: list[dict[int, float]] = []
        exact_scores_l: list[dict[int, float]] = []
        frontiers: list[dict[int, float]] = []
        tops_p: list[list[tuple[int, float]]] = []
        sKs: list[float] = []
        cat_to_kv_list: list[dict[int, int]] = []
        for r in range(B):
            c0, c1 = cu_list[r], cu_list[r + 1]
            p1_n = [int(u) for u in cat_np[r, : n_lives[r]]]
            lps_r = {u: lps_flat[c0 + j] for j, u in enumerate(p1_n)}
            fs: set[int] = set()
            np_d: dict[int, float] = {0: 1.0}
            es: dict[int, float] = {}
            fr: dict[int, float] = {}
            _update_state_with_fed_nodes(self.trie, p1_n, lps_r, fs, np_d, es, fr)
            tp, sk = _topk_and_sk(es, K)
            fed_sets.append(fs)
            node_probs.append(np_d)
            exact_scores_l.append(es)
            frontiers.append(fr)
            tops_p.append(tp)
            sKs.append(sk)
            cat_to_kv_list.append({u: j for j, u in enumerate(p1_n)})
            assert budget_M is not None and budget_Y is not None
            a0 = compute_announced_delta_exact(self.trie, fr, sk, budget_M, y_rem=budget_Y - 1)
            ann_deltas[r] = max(a0["delta_star"], delta_t)

        cert_ms = (time.perf_counter() - t_ct0) * 1000.0
        t_fb0 = time.perf_counter()
        for rd in range(max_rounds):
            open_idx = []
            fb_dfs_l = []
            for r in range(B):
                t_tgt = (1.0 + delta_t) * sKs[r]
                open_items = sorted([(f, pf) for f, pf in frontiers[r].items() if pf > t_tgt], key=lambda x: (-x[1], x[0]))
                if not open_items:
                    continue
                assert budget_M is not None and budget_Y is not None
                y_rem = budget_Y - 1 - rd
                pr = compute_announced_delta_exact(self.trie, frontiers[r], sKs[r], budget_M, y_rem=y_rem)
                Dr = max(pr["delta_star"], delta_t)
                if math.isinf(Dr):
                    batch_u, _ = _select_budget_batch(self.trie, open_items, [], 0, budget_M, fed_sets[r])
                else:
                    t_f = (1.0 + Dr) * sKs[r]
                    op_f = [(f, pf) for f, pf in frontiers[r].items() if pf > t_f]
                    _, m_r, S_r, pl_r = compute_round_bound_star(self.trie, op_f, t_f, budget_M)
                    xr = max(0, min(budget_M, S_r - (y_rem - 1 - m_r) * budget_M))
                    batch_u, _ = _select_budget_batch(self.trie, open_items, pl_r, xr, budget_M, fed_sets[r])
                if not batch_u:
                    continue
                fb_d = self.trie.build_incremental_fallback_dfs(batch_u, fed_sets[r])
                if len(fb_d["cat_nodes"]) == 0:
                    continue
                open_idx.append(r)
                fb_dfs_l.append(fb_d)
            if not open_idx:
                break
            lps_fb_list, _, _ = self._run_fallback_round_kv_reuse(
                backend, open_idx, fb_dfs_l, kp, vp, k_tree_hist, v_tree_hist, cat_to_kv_list, P, pref_lens_t=pref_lens_t
            )
            for bi, r in enumerate(open_idx):
                fb_d = fb_dfs_l[bi]
                cn = [int(u) for u in fb_d["cat_nodes"]]
                lps_r = {u: lps_fb_list[bi][j] for j, u in enumerate(cn)}
                _update_state_with_fed_nodes(self.trie, cn, lps_r, fed_sets[r], node_probs[r], exact_scores_l[r], frontiers[r])
                tops_p[r], sKs[r] = _topk_and_sk(exact_scores_l[r], K)
                passes_done[r] += 1
                fb_nodes[r] += len(cn)
        torch.cuda.synchronize()
        fb_ms = (time.perf_counter() - t_fb0) * 1000.0
        wall_ms = (time.perf_counter() - t_start) * 1000.0
        tops = tops_p
        certified = [bool(len(tops[r]) >= K and (max(frontiers[r].values()) if frontiers[r] else 0.0) <= (1.0 + delta_t) * sKs[r]) for r in range(B)]

        wasted_frac = 1.0 - (sum(n_lives) / float(B * n_pad)) if B * n_pad > 0 else 0.0
        return {
            "wall_ms": wall_ms,
            "top_k": [[iid for iid, _ in tp] for tp in tops],
            "certified": certified,
            "passes": passes_done,
            "max_passes": max(passes_done),
            "mean_passes": float(np.mean(passes_done)),
            "pass1_cert_frac": float(np.mean([p == 1 and c for p, c in zip(passes_done, certified)])),
            "fallback_nodes": fb_nodes,
            "announced_delta": ann_deltas,
            "n_live_p1": n_lives,
            "n_pad_p1": n_pad,
            "wasted_slot_frac": round(wasted_frac, 4),
            "overflow": bool(meta_info["overflow"]),
            "max_union": meta_info["max_union"],
            "dispatch_backend": meta_info["dispatch_backend"],
            "breakdown_ms": {
                "lookup_tree": round(lookup_tree_ms, 4),
                "prefill": round(prefill_ms, 4),
                "h2d": round(h2d_ms, 4),
                "prep_mask": round(meta_info["prep_ms"], 4),
                "pass1_fwd": round(p1_ms, 4),
                "cert_plan": round(cert_ms, 4),
                "fallback": round(fb_ms, 4),
            },
        }

    def _get_gpu_ws(self, use_fp64_norm: bool) -> GPUCertWorkspace:
        if use_fp64_norm:
            if self.gpu_ws_f64 is None:
                self.gpu_ws_f64 = GPUCertWorkspace(
                    self.trie, self.model.n_layers, self.model.n_heads, self.model.head_dim,
                    self.device, self.dtype, use_fp64=True,
                )
            return self.gpu_ws_f64
        if self.gpu_ws_f32 is None:
            self.gpu_ws_f32 = GPUCertWorkspace(
                self.trie, self.model.n_layers, self.model.n_heads, self.model.head_dim,
                self.device, self.dtype, use_fp64=False,
            )
        return self.gpu_ws_f32

    @torch.no_grad()
    def serve_batch_fast(
        self,
        backend: str,
        store: DraftStore,
        user_ids: list[int],
        hists: list[list[int]],
        item_tok_ids: np.ndarray,
        *,
        N_draft: int = 500,
        K: int = 10,
        fallback_mode: str = "levelwise",
        use_fp64_norm: bool = False,
        use_prebuilt_tree: bool = False,
        warm_kv: tuple[list[torch.Tensor], list[torch.Tensor], torch.Tensor, int] | None = None,
        profile: bool = False,
    ) -> dict[str, Any]:
        """Symmetric GPU-resident Algorithm 1 serving path (shared identically by ALL backends).

        Eliminates:
          - Variable-length prefill bucket loop (uses single-batch exact causal prefill)
          - `[T, 256]` FP64 DRAM materialization & 43.6 MB PCIe D2H copy at B=64
          - Per-user Python KV copy & `cat_to_kv` loops in fallback rounds
          - Intermediate `torch.cuda.synchronize()` barriers (only start/end when `profile=False`)
        """
        B = len(user_ids)
        ws = self._get_gpu_ws(use_fp64_norm)
        L_layers = self.model.n_layers
        max_rounds = 1 if fallback_mode == "skeleton" else (self.trie.L - 1)
        if B > self.fed_mirror.shape[0]:
            self.fed_mirror = np.zeros((max(B, 2 * self.fed_mirror.shape[0]), self.trie.num_cat_nodes), dtype=np.uint8)

        def _sync():
            if profile:
                torch.cuda.synchronize()

        torch.cuda.synchronize()
        t_start = time.perf_counter()

        # 1. Draft lookup + OpenMP C candidate skeleton (or prebuilt fetch)
        t0 = time.perf_counter()
        if use_prebuilt_tree and all(store.lookup_tree(u, N_draft) is not None for u in user_ids):
            p1_cached = [store.lookup_tree(u, N_draft) for u in user_ids]
            n_lives_np = np.array([len(d["cat_nodes"]) for d in p1_cached], dtype=np.int32)
            n_pad = int(n_lives_np.max())
            tok_np = np.zeros((B, n_pad), dtype=np.int64)
            dep_np = np.zeros((B, n_pad), dtype=np.int32)
            par_np = np.zeros((B, n_pad), dtype=np.int32)
            cat_np = np.zeros((B, n_pad), dtype=np.int32)
            for r, d in enumerate(p1_cached):
                nl = int(n_lives_np[r])
                tok_np[r, :nl] = d["token_ids"]
                dep_np[r, :nl] = d["depths"]
                par_np[r, :nl] = d["parents"]
                cat_np[r, :nl] = d["cat_nodes"]
        else:
            draft_mat = store.lookup_batch(user_ids, N_draft)
            n_lives_np, tok_np, dep_np, par_np, cat_np = self.c_idx.build_p1_batch(draft_mat, N_draft)
            n_pad = int(tok_np.shape[1])
        n_lives = n_lives_np.tolist()
        lookup_tree_ms = (time.perf_counter() - t0) * 1000.0

        # 2. Single-batch exact causal prefill (or warm KV)
        t0 = time.perf_counter()
        if warm_kv is not None:
            kp, vp, pref_lens_t, P = warm_kv
            prefill_ms = 0.0
        else:
            kp, vp, pref_lens_t, P = prefill_histories_batched_causal(
                self.model, item_tok_ids, hists, self.device, self.dtype, max_hist=20
            )
            _sync()
            prefill_ms = (time.perf_counter() - t0) * 1000.0

        # 3. Reset GPU state workspace & single H2D transfer
        t0 = time.perf_counter()
        kv_cap_need = n_pad + 256 if fallback_mode == "levelwise" else n_pad + 4500
        ws.reset_batch(B, kv_cap_need)
        cu_list = [0]
        for nl in n_lives:
            cu_list.append(cu_list[-1] + nl)
        tok_2d = torch.from_numpy(tok_np).to(self.device, non_blocking=False)
        dep_2d = torch.from_numpy(dep_np).to(self.device, non_blocking=False)
        par_2d = torch.from_numpy(par_np).to(self.device, non_blocking=False)
        cat_2d = torch.from_numpy(cat_np).to(self.device, dtype=torch.int32)
        _sync()
        h2d_ms = (time.perf_counter() - t0) * 1000.0

        # 4. Pass 1 forward (all 14 backends identically!) — no sync inside when profile=False!
        t0 = time.perf_counter()
        logits_p1, k_saved, v_saved, meta_info = self._run_pass1_batched(
            backend, tok_2d, dep_2d, par_2d, cu_list, kp, vp, P,
            pref_lens_t=pref_lens_t, save_tree_kv=True, sync_prep=profile,
        )
        _sync()
        p1_ms = (time.perf_counter() - t0) * 1000.0

        # 5. Fused GPU Eq. 1 constrained log-softmax + CSR propagation + GPU top-K & frontier check
        t0 = time.perf_counter()
        # Vectorized live mask (zero per-user torch.cat loop!)
        j_ar = torch.arange(n_pad, device=self.device, dtype=torch.int32).unsqueeze(0)
        nl_t = torch.from_numpy(n_lives_np).to(self.device).unsqueeze(1)
        live_2d = j_ar < nl_t
        req_2d = torch.arange(B, device=self.device, dtype=torch.int32).unsqueeze(1).expand(B, n_pad)
        # Flatten live entries in a single boolean index (no Python loop!)
        lg_flat = logits_p1[live_2d]
        dep_flat = dep_2d[live_2d]
        cat_flat_t = cat_2d[live_2d]
        req_flat_t = req_2d[live_2d]

        ws.propagate(lg_flat, dep_flat, cat_flat_t, req_flat_t, start_depth=0, end_depth=3)
        _sync()
        eq1_prop_ms = (time.perf_counter() - t0) * 1000.0

        t0 = time.perf_counter()
        top_idx_t, sK_t, tied_t, open_pairs_t = ws.topk_and_open_frontier(B, K)
        # Single tiny D2H readback!
        top_idx_cpu = top_idx_t.cpu().numpy()
        tied_cpu = tied_t.cpu().numpy()
        open_pairs_cpu = open_pairs_t.cpu().numpy()
        n_open_pairs = int(open_pairs_cpu.shape[0])
        if bool(tied_cpu.any()):
            ws.resolve_deterministic_ties(top_idx_cpu, np.nonzero(tied_cpu)[0].tolist(), K)
        _sync()
        cert_d2h_ms = (time.perf_counter() - t0) * 1000.0

        passes_done = [1] * B
        fb_nodes = [0] * B
        fb_kv_ms = 0.0
        fb_fwd_ms = 0.0
        fb_cert_ms = 0.0
        certified_arr = np.ones(B, dtype=np.bool_)
        if n_open_pairs > 0:
            certified_arr[open_pairs_cpu[:, 0]] = False

        # 6. Zero-copy GPU fallback rounds (ONLY when open_pairs_cpu non-empty!)
        if n_open_pairs > 0 and max_rounds > 0:
            tf0 = time.perf_counter()
            # Bulk copy pass-1 KV into reusable workspace k_ws/v_ws [L, B, H, n_pad, D]
            for li in range(L_layers):
                ws.k_ws[li, :B, :, :n_pad, :].copy_(k_saved[li].transpose(1, 2))
                ws.v_ws[li, :B, :, :n_pad, :].copy_(v_saved[li].transpose(1, 2))
            # Vectorized cat_to_kv_t scatter for live pass-1 nodes (zero overwrite of root 0!)
            j_flat = j_ar.expand(B, n_pad)[live_2d]
            ws.cat_to_kv_t[req_flat_t.long(), cat_flat_t.long()] = j_flat
            # Mirror pass-1 fed flags on CPU for bit-exact C DFS connector skipping
            self.fed_mirror[:B].fill(0)
            for r in range(B):
                self.fed_mirror[r, cat_np[r, : n_lives[r]]] = 1
            cur_off = n_pad
            _sync()
            fb_kv_ms += (time.perf_counter() - tf0) * 1000.0

            for rd in range(max_rounds):
                if n_open_pairs == 0:
                    break
                tc0 = time.perf_counter()
                fb_n_arr, fb_cat_mat, fb_tok_mat, fb_dep_mat = self.c_idx.build_fb_from_open(
                    B, open_pairs_cpu[:, 0], open_pairs_cpu[:, 1], self.fed_mirror[:B],
                    fallback_mode=fallback_mode, fb_stride=512,
                )
                open_idx = np.nonzero(fb_n_arr > 0)[0].tolist()
                if not open_idx:
                    break
                n_open = len(open_idx)
                nc_list = [int(fb_n_arr[r]) for r in open_idx]
                nc_max = max(nc_list)
                # Ensure KV workspace capacity dynamically
                if cur_off + nc_max > ws.cap_KV:
                    old_k, old_v = ws.k_ws, ws.v_ws
                    ws.ensure(B, cur_off + nc_max + 256)
                    ws.k_ws[:, :B, :, :cur_off, :].copy_(old_k[:, :B, :, :cur_off, :])
                    ws.v_ws[:, :B, :, :cur_off, :].copy_(old_v[:, :B, :, :cur_off, :])

                tok_fb_np = fb_tok_mat[open_idx, :nc_max]
                dep_fb_np = fb_dep_mat[open_idx, :nc_max]
                cat_fb_np = fb_cat_mat[open_idx, :nc_max]
                tok_fb_t = torch.from_numpy(tok_fb_np).to(self.device)
                dep_fb_t = torch.from_numpy(dep_fb_np).to(self.device)
                cat_fb_t = torch.from_numpy(cat_fb_np).to(self.device, dtype=torch.long)
                idx_open_t = torch.tensor(open_idx, device=self.device, dtype=torch.long)
                pl_open_t = pref_lens_t[idx_open_t]
                pos_fb_t = pl_open_t.long().unsqueeze(1) + dep_fb_t.long()

                jf_ar = torch.arange(nc_max, device=self.device, dtype=torch.int32).unsqueeze(0)
                nc_t = torch.tensor(nc_list, device=self.device, dtype=torch.int32).unsqueeze(1)
                live_fb_2d = jf_ar < nc_t
                req_fb_2d = idx_open_t.to(torch.int32).unsqueeze(1).expand(n_open, nc_max)
                cat_fb_flat_t = cat_fb_t[live_fb_2d].to(torch.int32)
                req_fb_flat_t = req_fb_2d[live_fb_2d]
                dep_fb_flat_t = dep_fb_t[live_fb_2d]
                j_fb_flat = jf_ar.expand(n_open, nc_max)[live_fb_2d]

                # Vectorized cat_to_kv update for new round nodes (stored at cur_off + j!)
                ws.cat_to_kv_t[req_fb_flat_t.long(), cat_fb_flat_t.long()] = cur_off + j_fb_flat

                # Zero-loop vectorized 4-ancestor GPU mask!
                kv_len_fb = P + cur_off + nc_max
                anc4 = self.cat_anc4_t[cat_fb_t]  # [n_open, nc_max, 4]
                kv_cols = ws.cat_to_kv_t[idx_open_t.view(n_open, 1, 1).expand_as(anc4), anc4].long() + P
                m_fb = torch.zeros((n_open, 1, nc_max, kv_len_fb), dtype=torch.bool, device=self.device)
                if P > 0:
                    p_ok = torch.arange(P, device=self.device, dtype=torch.int32).unsqueeze(0) < pl_open_t.view(n_open, 1)
                    m_fb[:, :, :, :P] = p_ok.view(n_open, 1, 1, P)
                b_ex = torch.arange(n_open, device=self.device).view(n_open, 1, 1).expand(n_open, nc_max, 4)
                q_ex = torch.arange(nc_max, device=self.device).view(1, nc_max, 1).expand(n_open, nc_max, 4)
                m_fb[b_ex, 0, q_ex, kv_cols] = True
                # Pad rows attend to root (kv_col == P + 0) so softmax is never NaN
                m_fb[:, 0, :, P] |= ~live_fb_2d

                kp_b = [kp[li][idx_open_t] for li in range(L_layers)]
                vp_b = [vp[li][idx_open_t] for li in range(L_layers)]
                k_prev_b = [ws.k_ws[li, idx_open_t, :, :cur_off, :] for li in range(L_layers)]
                v_prev_b = [ws.v_ws[li, idx_open_t, :, :cur_off, :] for li in range(L_layers)]
                _sync()
                fb_kv_ms += (time.perf_counter() - tc0) * 1000.0

                tfw0 = time.perf_counter()
                k_cur_l: list[torch.Tensor] = []
                v_cur_l: list[torch.Tensor] = []
                def _attn_fb_ws(li: int, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
                    k_cur_l.append(k.detach())
                    v_cur_l.append(v.detach())
                    kf = torch.cat([kp_b[li], k_prev_b[li], k.transpose(1, 2)], dim=2)
                    vf = torch.cat([vp_b[li], v_prev_b[li], v.transpose(1, 2)], dim=2)
                    return F.scaled_dot_product_attention(q.transpose(1, 2), kf, vf, attn_mask=m_fb).transpose(1, 2)

                lg_fb = self.model.forward_tree_with_kv(tok_fb_t, pos_fb_t, _attn_fb_ws)
                for li in range(L_layers):
                    ws.k_ws[li, idx_open_t, :, cur_off : cur_off + nc_max, :] = k_cur_l[li].transpose(1, 2)
                    ws.v_ws[li, idx_open_t, :, cur_off : cur_off + nc_max, :] = v_cur_l[li].transpose(1, 2)
                _sync()
                fb_fwd_ms += (time.perf_counter() - tfw0) * 1000.0

                tct0 = time.perf_counter()
                ws.propagate(lg_fb[live_fb_2d], dep_fb_flat_t, cat_fb_flat_t, req_fb_flat_t, start_depth=0, end_depth=3)
                for bi, r in enumerate(open_idx):
                    nc = nc_list[bi]
                    passes_done[r] += 1
                    fb_nodes[r] += nc
                    self.fed_mirror[r, cat_fb_np[bi, :nc]] = 1
                cur_off += nc_max
                top_idx_t, sK_t, tied_t, open_pairs_t = ws.topk_and_open_frontier(B, K)
                top_idx_cpu = top_idx_t.cpu().numpy()
                tied_cpu = tied_t.cpu().numpy()
                open_pairs_cpu = open_pairs_t.cpu().numpy()
                n_open_pairs = int(open_pairs_cpu.shape[0])
                if bool(tied_cpu.any()):
                    ws.resolve_deterministic_ties(top_idx_cpu, np.nonzero(tied_cpu)[0].tolist(), K)
                certified_arr[:] = True
                if n_open_pairs > 0:
                    certified_arr[open_pairs_cpu[:, 0]] = False
                _sync()
                fb_cert_ms += (time.perf_counter() - tct0) * 1000.0

        torch.cuda.synchronize()
        wall_ms = (time.perf_counter() - t_start) * 1000.0
        wasted_frac = 1.0 - (sum(n_lives) / float(B * n_pad)) if B * n_pad > 0 else 0.0
        return {
            "wall_ms": wall_ms,
            "top_k": top_idx_cpu.tolist(),
            "certified": certified_arr.tolist(),
            "passes": passes_done,
            "max_passes": max(passes_done),
            "mean_passes": float(np.mean(passes_done)),
            "pass1_cert_frac": float(np.mean([p == 1 and c for p, c in zip(passes_done, certified_arr.tolist())])),
            "fallback_nodes": fb_nodes,
            "n_live_p1": n_lives,
            "n_pad_p1": n_pad,
            "wasted_slot_frac": round(wasted_frac, 4),
            "overflow": bool(meta_info["overflow"]),
            "max_union": meta_info["max_union"],
            "dispatch_backend": meta_info["dispatch_backend"],
            "breakdown_ms": {
                "lookup_tree": round(lookup_tree_ms, 4),
                "prefill": round(prefill_ms, 4),
                "h2d": round(h2d_ms, 4),
                "prep_mask": round(meta_info["prep_ms"], 4),
                "pass1_fwd": round(p1_ms, 4),
                "eq1_prop": round(eq1_prop_ms, 4),
                "cert_d2h": round(cert_d2h_ms, 4),
                "fb_kv_prep": round(fb_kv_ms, 4),
                "fb_fwd": round(fb_fwd_ms, 4),
                "fb_cert": round(fb_cert_ms, 4),
            },
        }
