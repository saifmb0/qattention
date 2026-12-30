"""Symmetric GPU-resident critical-path runtime for GOAL2 SIDECAR v2.

Shared identically by ALL competing attention backends (`rel_sdpa`, `rel_flex`, `rel_spancast`,
`orig_qattn`, `orig_qattn_nocomp`, `dfs_compact_*`, `ctrl_dense_es_*`, `ours_gw_*`):
  1. Single-batch exact causal prefill (`prefill_histories_batched_causal`): right-pad histories
     with PAD_TOKEN_ID -> ONE batched forward; causal masking guarantees bit-identical KV at [0..P_r).
  2. Fused Triton GPU Eq. 1 constrained log-softmax + sparse trie propagation + chain rule #2
     (eliminates `[T, 256]` global write and 43.6 MB PCIe D2H copy at B=64!).
     Supports both `use_fp64=False` (shifted FP32 log-domain) and `use_fp64=True` (FP64 registers
     via libdevice exp/log + FP64 state).
  3. GPU top-K + exact frontier check (`st_front_lp > sK[:, None]`), transferring only `< 4 KB`
     compact `(r, f)` open-frontier pairs to host (with exact deterministic tie-break fallback
     if a tie occurs at rank K).
  4. Zero-copy reusable GPU tree KV workspace + vectorized `scatter_` `cat_to_kv_t` for live
     multi-pass fallback rounds (eliminates per-user Python KV copy & dict loops!).
  5. Zero intermediate `torch.cuda.synchronize()` calls outside `profile=True`.
"""
from __future__ import annotations

import math
import time
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice

from src.pragmatic.sidecar_trie import CODEBOOK_SIZE, PAD_TOKEN_ID
from src.pragmatic.sidecar_v2_algos import CatalogTrieV2

_INVALID_TARGET = -2147483648  # INT32_MIN


@torch.no_grad()
def prefill_histories_batched_causal(
    model,
    item_tok_ids: np.ndarray,
    hists: list[list[int]],
    device: torch.device,
    dtype: torch.dtype,
    *,
    max_hist: int = 20,
) -> tuple[list[torch.Tensor], list[torch.Tensor], torch.Tensor, int]:
    """Single-batch right-padded causal prefill — KV at [0..P_r) is exact & unpadded-equivalent."""
    B = len(hists)
    tok_seqs = [item_tok_ids[h[-max_hist:]].reshape(-1) for h in hists]
    lens = [int(len(s)) for s in tok_seqs]
    p_max = max(lens)
    pref_lens_t = torch.tensor(lens, dtype=torch.int32, device=device)
    if p_max == 0:
        kp = [torch.empty((B, model.n_heads, 0, model.head_dim), device=device, dtype=dtype) for _ in range(model.n_layers)]
        vp = [torch.empty((B, model.n_heads, 0, model.head_dim), device=device, dtype=dtype) for _ in range(model.n_layers)]
        return kp, vp, pref_lens_t, 0
    pref_np = np.full((B, p_max), PAD_TOKEN_ID, dtype=np.int64)
    for r, seq in enumerate(tok_seqs):
        L = lens[r]
        if L > 0:
            pref_np[r, :L] = seq
    pref_t = torch.from_numpy(pref_np).to(device)
    kp, vp = model.prefill_kv(pref_t)
    return kp, vp, pref_lens_t, p_max


@triton.jit
def _fused_eq1_prop_kernel(
    logits_ptr,        # [T, V]
    depths_ptr,        # [T] int32
    cats_ptr,          # [T] int32
    reqs_ptr,          # [T] int32 (row -> batch index r in 0..B-1)
    child_map_ptr,     # [NC, 256] int32 (ti >= 0 internal, < 0 leaf -(iid+1), INT32_MIN invalid)
    chain_item_ptr,    # [NC] int32 (>= 0 single-item chain resolution, else -1)
    st_fed_ptr,        # [B, NC] uint8
    st_node_lp_ptr,    # [B, NC] float32 or float64
    st_front_lp_ptr,   # [B, NC] float32 or float64
    st_item_lp_ptr,    # [B, NI] float32 or float64
    lg_stride_t,
    NC,
    NI,
    TARGET_DEPTH: tl.constexpr,
    USE_FP64: tl.constexpr,
    INVALID_TGT: tl.constexpr,
):
    t = tl.program_id(0)
    dep = tl.load(depths_ptr + t)
    if dep != TARGET_DEPTH:
        return
    r = tl.load(reqs_ptr + t)
    u = tl.load(cats_ptr + t)
    fed_off = r * NC + u
    if tl.load(st_fed_ptr + fed_off) != 0:
        return

    cols = tl.arange(0, 256)
    ti = tl.load(child_map_ptr + u * 256 + cols)
    adm = ti != INVALID_TGT
    lgt = tl.load(logits_ptr + t * lg_stride_t + dep * 256 + cols)

    if USE_FP64:
        lgt64 = lgt.to(tl.float64)
        lgt_m = tl.where(adm, lgt64, -1e300)
        mx = tl.max(lgt_m, axis=0)
        ex = tl.where(adm, libdevice.exp(lgt_m - mx), 0.0)
        lse = mx + libdevice.log(tl.sum(ex, axis=0))
        pu = tl.load(st_node_lp_ptr + r * NC + u) if TARGET_DEPTH > 0 else tl.full((), 0.0, tl.float64)
        pc = pu + (lgt64 - lse)
        neg_inf = tl.full((), -1e300, tl.float64)
    else:
        lgt32 = lgt.to(tl.float32)
        lgt_m = tl.where(adm, lgt32, -1e30)
        mx = tl.max(lgt_m, axis=0)
        ex = tl.where(adm, tl.exp(lgt_m - mx), 0.0)
        lse = mx + tl.log(tl.sum(ex, axis=0))
        pu = tl.load(st_node_lp_ptr + r * NC + u) if TARGET_DEPTH > 0 else tl.full((), 0.0, tl.float32)
        pc = pu + (lgt32 - lse)
        neg_inf = tl.full((), -1e30, tl.float32)

    # Mark u fed & remove from active frontier
    tl.store(st_fed_ptr + fed_off, 1)
    tl.store(st_front_lp_ptr + fed_off, neg_inf)

    # Leaf targets: ti < 0 & adm -> iid = -ti - 1
    is_leaf = adm & (ti < 0)
    iid = tl.where(is_leaf, -ti - 1, 0)
    tl.store(st_item_lp_ptr + r * NI + iid, pc, mask=is_leaf)

    # Internal targets: ti >= 0 & not already fed
    is_int = adm & (ti >= 0)
    ti_safe = tl.where(is_int, ti, 0)
    already_f = tl.load(st_fed_ptr + r * NC + ti_safe, mask=is_int, other=1) != 0
    upd_int = is_int & (~already_f)
    tl.store(st_node_lp_ptr + r * NC + ti_safe, pc, mask=upd_int)
    ci = tl.load(chain_item_ptr + ti_safe, mask=upd_int, other=-1)
    is_chain = upd_int & (ci >= 0)
    is_front = upd_int & (ci < 0)
    tl.store(st_item_lp_ptr + r * NI + tl.where(is_chain, ci, 0), pc, mask=is_chain)
    tl.store(st_front_lp_ptr + r * NC + ti_safe, pc, mask=is_front)


class GPUCertWorkspace:
    """Reusable GPU state for fused Eq. 1 + CSR propagation + zero-copy fallback KV reuse."""

    def __init__(self, trie: CatalogTrieV2, n_layers: int, n_heads: int, head_dim: int, device: torch.device, kv_dtype: torch.dtype, *, use_fp64: bool = False):
        self.trie = trie
        self.device = device
        self.n_layers = n_layers
        self.n_heads = n_heads
        self.head_dim = head_dim
        self.kv_dtype = kv_dtype
        self.use_fp64 = use_fp64
        self.st_dtype = torch.float64 if use_fp64 else torch.float32
        self.neg_inf = -1e300 if use_fp64 else -1e30
        self.NC = int(trie.num_cat_nodes)
        self.NI = int(trie.num_items)

        # Immutable [NC, 256] int32 child map on GPU
        cmap = np.full((self.NC, CODEBOOK_SIZE), _INVALID_TARGET, dtype=np.int32)
        for u in range(self.NC):
            s0, s1 = int(trie.child_offsets[u]), int(trie.child_offsets[u + 1])
            for kk in range(s0, s1):
                cmap[u, int(trie.child_codes[kk])] = int(trie.child_targets[kk])
        self.child_map_t = torch.from_numpy(cmap).to(device)
        self.chain_item_t = torch.from_numpy(np.ascontiguousarray(trie.chain_item, dtype=np.int32)).to(device)

        self.cap_B = 0
        self.cap_KV = 0
        self.st_fed: torch.Tensor | None = None
        self.st_node_lp: torch.Tensor | None = None
        self.st_front_lp: torch.Tensor | None = None
        self.st_item_lp: torch.Tensor | None = None
        self.cat_to_kv_t: torch.Tensor | None = None
        self.k_ws: torch.Tensor | None = None
        self.v_ws: torch.Tensor | None = None
        self.ensure(64, 768)

    def ensure(self, B: int, kv_len: int):
        if B > self.cap_B:
            nb = max(B, self.cap_B)
            self.st_fed = torch.zeros((nb, self.NC), dtype=torch.uint8, device=self.device)
            self.st_node_lp = torch.full((nb, self.NC), self.neg_inf, dtype=self.st_dtype, device=self.device)
            self.st_front_lp = torch.full((nb, self.NC), self.neg_inf, dtype=self.st_dtype, device=self.device)
            self.st_item_lp = torch.full((nb, self.NI), self.neg_inf, dtype=self.st_dtype, device=self.device)
            self.cat_to_kv_t = torch.zeros((nb, self.NC), dtype=torch.int32, device=self.device)
            self.cap_B = nb
        if B > self.cap_B or kv_len > self.cap_KV:
            nb = self.cap_B
            nk = max(kv_len, self.cap_KV)
            self.k_ws = torch.empty((self.n_layers, nb, self.n_heads, nk, self.head_dim), dtype=self.kv_dtype, device=self.device)
            self.v_ws = torch.empty((self.n_layers, nb, self.n_heads, nk, self.head_dim), dtype=self.kv_dtype, device=self.device)
            self.cap_KV = nk

    def reset_batch(self, B: int, kv_len: int):
        self.ensure(B, kv_len)
        self.st_fed[:B].zero_()
        self.st_front_lp[:B].fill_(self.neg_inf)
        self.st_item_lp[:B].fill_(self.neg_inf)

    def propagate(
        self,
        logits_flat: torch.Tensor,   # [T, V]
        depths_flat: torch.Tensor,   # [T] int32
        cats_flat: torch.Tensor,     # [T] int32
        reqs_flat: torch.Tensor,     # [T] int32
        *,
        start_depth: int = 0,
        end_depth: int = 3,
    ):
        T = int(logits_flat.shape[0])
        if T == 0:
            return
        lg_c = logits_flat if logits_flat.stride(1) == 1 else logits_flat.contiguous()
        for td in range(start_depth, end_depth + 1):
            _fused_eq1_prop_kernel[(T,)](
                lg_c, depths_flat, cats_flat, reqs_flat,
                self.child_map_t, self.chain_item_t,
                self.st_fed, self.st_node_lp, self.st_front_lp, self.st_item_lp,
                lg_c.stride(0), self.NC, self.NI,
                TARGET_DEPTH=td, USE_FP64=self.use_fp64, INVALID_TGT=_INVALID_TARGET,
                num_warps=4,
            )

    def topk_and_open_frontier(self, B: int, K: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return `(top_idx [B, K], sK [B], tied_mask [B], open_pairs [M, 2] (r, f))`."""
        item_lp = self.st_item_lp[:B]
        top_vals, top_idx = torch.topk(item_lp, k=K, dim=1, largest=True, sorted=True)
        sK = top_vals[:, K - 1]
        # Detect any exact tie at rank K (rare; resolved deterministically by smallest item_id on CPU)
        tied_mask = (item_lp == sK.unsqueeze(1)).sum(dim=1) > 1
        open_mask = self.st_front_lp[:B] > sK.unsqueeze(1)
        open_pairs = torch.nonzero(open_mask, as_tuple=False)  # [M, 2] int64 (r, f)
        return top_idx, sK, tied_mask, open_pairs

    def resolve_deterministic_ties(self, top_idx_cpu: np.ndarray, tied_rows: list[int], K: int):
        """Ensure exact (-score, item_id) ordering whenever exact ties occur at rank K."""
        for r in tied_rows:
            row = self.st_item_lp[r].cpu().numpy()
            order = np.lexsort((np.arange(self.NI), -row))
            top_idx_cpu[r] = order[:K]
