"""Faithful implementation of SIDECAR (arXiv:2611.32855v1) Algorithms 1 & 2, Eq. 1, Appendix C,
exhaustive FP32 Model-K reference, Section 3 chain rules, and implicit weighted ALS draft builder.

Key guarantees checked explicitly:
  - Eq. 1 child-only constrained softmax (computed in float64, never full-vocab softmax + mask).
  - Algorithm 1: level-wise fallback (PRIMARY) with all 3 Sec. 3 chain rules + separate skeleton round.
  - Algorithm 2 (BUDGET-SIDECAR): lines 1-10 verbatim including draft-order capped pass 1,
    exact breakpoint search (Appendix C Eq. 8), announced factor 1 + delta*(M, Y), Y_min(M),
    replanning, optimal cap selection minimizing S + m*M, schedule x_r (Eq. 4), speculative node
    filling preserving tree-attention parent connectors, and conservative handling of A4/A5 edge cases.
  - Separate unplanned truncated Algorithm 1 control (never substituted for Algorithm 2).
"""
from __future__ import annotations

import math
from typing import Any

import numpy as np
import torch

from src.pragmatic.sidecar_trie import BOS_TOKEN_ID, CODEBOOK_SIZE


class CatalogTrieV2:
    """4-level SID catalog trie with Section-3 chain rules and Appendix-C planning tables."""

    def __init__(self, item_sids: np.ndarray):
        assert item_sids.ndim == 2 and item_sids.shape[1] == 4
        item_sids = np.ascontiguousarray(item_sids, dtype=np.int32)
        self.L = 4
        self.item_sids = item_sids
        self.num_items = int(item_sids.shape[0])
        self.item_tok_ids = item_sids + np.array([0, 256, 512, 768], dtype=np.int32)[None, :]

        cat_depth = [0]
        cat_tok = [BOS_TOKEN_ID]
        cat_parent = [0]
        children_map: list[dict[int, int]] = [{}]
        d3_leaves: dict[int, dict[int, int]] = {}
        item_paths = np.zeros((self.num_items, 4), dtype=np.int32)

        for item_id in range(self.num_items):
            c0, c1, c2, c3 = (int(x) for x in item_sids[item_id])
            cur = 0
            for lvl, c in enumerate((c0, c1, c2)):
                nxt = children_map[cur].get(c)
                if nxt is None:
                    nxt = len(cat_depth)
                    children_map[cur][c] = nxt
                    cat_depth.append(lvl + 1)
                    cat_tok.append(lvl * CODEBOOK_SIZE + c)
                    cat_parent.append(cur)
                    children_map.append({})
                cur = nxt
                item_paths[item_id, lvl + 1] = cur
            d3_leaves.setdefault(cur, {})
            assert c3 not in d3_leaves[cur], f"duplicate SID for item {item_id}"
            d3_leaves[cur][c3] = item_id

        self.num_cat_nodes = len(cat_depth)
        self.cat_depth = np.asarray(cat_depth, dtype=np.int32)
        self.cat_token_id = np.asarray(cat_tok, dtype=np.int32)
        self.cat_parent = np.asarray(cat_parent, dtype=np.int32)
        self.item_paths = item_paths
        self.children_map = children_map
        self.d3_leaves = d3_leaves

        # Admissible children counts & bottom-up single-item chain resolution
        cat_nchildren = np.zeros(self.num_cat_nodes, dtype=np.int32)
        for u in range(self.num_cat_nodes):
            cat_nchildren[u] = len(children_map[u]) if self.cat_depth[u] < 3 else len(d3_leaves[u])
        self.cat_nchildren = cat_nchildren
        self.cat_is_branching = (cat_nchildren >= 2).astype(np.int32)

        subtree_items = np.zeros(self.num_cat_nodes, dtype=np.int32)
        chain_item = np.full(self.num_cat_nodes, -1, dtype=np.int32)
        any_item = np.full(self.num_cat_nodes, -1, dtype=np.int32)
        for u in range(self.num_cat_nodes - 1, -1, -1):
            if self.cat_depth[u] == 3:
                subtree_items[u] = len(d3_leaves[u])
                any_item[u] = next(iter(d3_leaves[u].values()))
            else:
                tot = 0
                rep = -1
                for ch in children_map[u].values():
                    tot += int(subtree_items[ch])
                    rep = int(any_item[ch])
                subtree_items[u] = tot
                any_item[u] = rep
            if subtree_items[u] == 1:
                chain_item[u] = any_item[u]
        self.subtree_items = subtree_items
        self.chain_item = chain_item

        # Admissible child mask [N_cat, 256] bool
        adm_mask = np.zeros((self.num_cat_nodes, CODEBOOK_SIZE), dtype=np.bool_)
        for u in range(self.num_cat_nodes):
            if self.cat_depth[u] < 3:
                for c in children_map[u]:
                    adm_mask[u, c] = True
            else:
                for c in d3_leaves[u]:
                    adm_mask[u, c] = True
        self.adm_mask_local = adm_mask

        # Catalog skeleton membership: root OR branching OR ancestor of a branching node
        # Equivalently: u == 0 OR chain_item[u] < 0!
        in_skel = np.zeros(self.num_cat_nodes, dtype=np.bool_)
        for u in range(self.num_cat_nodes - 1, -1, -1):
            if u == 0 or self.cat_is_branching[u]:
                in_skel[u] = True
            elif self.cat_depth[u] < 3:
                for ch in children_map[u].values():
                    if in_skel[ch]:
                        in_skel[u] = True
                        break
        self.in_catalog_skeleton = in_skel
        self.catalog_skeleton_nodes = np.nonzero(in_skel)[0].astype(np.int32)

        # Verify equivalence: every non-root non-skeleton node has subtree_items == 1
        assert np.all(chain_item[~in_skel] >= 0), "non-skeleton node must be a single-item chain"

        # Section-3 chain rule #3: for each non-chain internal node u, record the unary run
        # u -> c1 -> ... -> v ending at the first branching node v (v == u if u is branching).
        unary_jump_path: list[list[int]] = [[] for _ in range(self.num_cat_nodes)]
        unary_jump_target = np.arange(self.num_cat_nodes, dtype=np.int32)
        for u in range(self.num_cat_nodes):
            if chain_item[u] >= 0:
                continue
            path = [u]
            cur = u
            while not self.cat_is_branching[cur] and self.cat_depth[cur] < 3:
                nxt = next(iter(children_map[cur].values()))
                path.append(nxt)
                cur = nxt
            unary_jump_path[u] = path
            unary_jump_target[u] = cur
        self.unary_jump_path = unary_jump_path
        self.unary_jump_target = unary_jump_target

        # Subtree skeleton nodes S(f) and skeleton sizes sigma(f) = |S(f)|
        # Note: For non-chain node f, S(f) = {w in subtree(f) : in_skel[w]} (includes f itself).
        skel_subtree_nodes: list[list[int]] = [[] for _ in range(self.num_cat_nodes)]
        sigma = np.zeros(self.num_cat_nodes, dtype=np.int32)
        # Skeleton nodes in subtree grouped by relative level j = depth(w) - depth(f)
        # Also compute Appendix C planning tables for every non-chain node f!
        skel_by_rel_lvl: list[list[list[int]]] = [[] for _ in range(self.num_cat_nodes)]
        c_j_list: list[list[int]] = [[] for _ in range(self.num_cat_nodes)]
        K_f = np.zeros(self.num_cat_nodes, dtype=np.int32)
        res_depth = np.zeros(self.num_cat_nodes, dtype=np.int32)
        plan_cost_tables: list[np.ndarray] = [np.zeros((0, 0), dtype=np.int32) for _ in range(self.num_cat_nodes)]
        plan_min_tables: list[np.ndarray] = [np.zeros((0, 0), dtype=np.int32) for _ in range(self.num_cat_nodes)]
        max_m = self.L - 2  # 2 for L=4

        for u in range(self.num_cat_nodes - 1, -1, -1):
            if not in_skel[u]:
                continue
            max_rel = self.L - 1 - int(self.cat_depth[u])
            lvls: list[list[int]] = [[] for _ in range(max_rel + 1)]
            lvls[0] = [u]
            if self.cat_depth[u] < 3:
                for ch in children_map[u].values():
                    if in_skel[ch]:
                        for r_i, sub_l in enumerate(skel_by_rel_lvl[ch]):
                            lvls[r_i + 1].extend(sub_l)
            # Trim trailing empty levels
            while len(lvls) > 1 and not lvls[-1]:
                lvls.pop()
            skel_by_rel_lvl[u] = lvls
            flat_s = [w for lv in lvls for w in lv]
            skel_subtree_nodes[u] = flat_s
            sigma[u] = len(flat_s)
            cj = [len(lv) for lv in lvls]
            c_j_list[u] = cj
            kf = max(cj)
            K_f[u] = kf
            res_depth[u] = len(lvls)

            # Prefix sums of skeleton sizes sorted descending at each relative level j
            pref_sums = []
            for lv in lvls:
                sz = sorted((int(sigma[w]) for w in lv), reverse=True)
                ps = [0]
                for s in sz:
                    ps.append(ps[-1] + s)
                pref_sums.append(ps)

            # S_ell(u, k) for ell in 0..max_m and k in 1..kf (1-indexed via col k-1)
            S_tbl = np.zeros((max_m + 1, kf), dtype=np.int32)
            max_ell_u = len(lvls) - 1
            for ell in range(max_m + 1):
                for k in range(1, kf + 1):
                    total = 0
                    for j in range(min(ell, len(lvls))):
                        total += min(cj[j], k)
                    if ell <= max_ell_u:
                        k_clip = min(k, len(lvls[ell]))
                        total += pref_sums[ell][k_clip]
                    S_tbl[ell, k - 1] = total
            # T_f[m][k-1] = min_{ell <= m} S_ell(u, k)
            T_tbl = np.minimum.accumulate(S_tbl, axis=0)
            plan_cost_tables[u] = S_tbl
            plan_min_tables[u] = T_tbl

        self.skel_subtree_nodes = skel_subtree_nodes
        self.skel_by_rel_lvl = skel_by_rel_lvl
        self.sigma = sigma
        self.c_j = c_j_list
        self.K_f = K_f
        self.res_depth = res_depth
        self.plan_cost_tables = plan_cost_tables  # [ell, k-1]
        self.plan_min_tables = plan_min_tables    # [m, k-1]

        # Static DFS preorder of full catalog skeleton & full trie
        self.full_skel_dfs = self._build_static_dfs(self.catalog_skeleton_nodes)
        self.full_trie_dfs = self._build_static_dfs(np.arange(self.num_cat_nodes, dtype=np.int32))
        self.cat_to_full_trie_idx = np.full(self.num_cat_nodes, -1, dtype=np.int32)
        for idx, u in enumerate(self.full_trie_dfs["cat_nodes"]):
            self.cat_to_full_trie_idx[int(u)] = idx

        # Also build flat child CSR for fast traversal
        child_offsets = np.zeros(self.num_cat_nodes + 1, dtype=np.int32)
        c_codes, c_targets = [], []
        for u in range(self.num_cat_nodes):
            if self.cat_depth[u] < 3:
                for c, ch in sorted(children_map[u].items()):
                    c_codes.append(c)
                    c_targets.append(ch)
            else:
                for c, iid in sorted(d3_leaves[u].items()):
                    c_codes.append(c)
                    c_targets.append(-(iid + 1))
            child_offsets[u + 1] = len(c_codes)
        self.child_offsets = child_offsets
        self.child_codes = np.asarray(c_codes, dtype=np.int32)
        self.child_targets = np.asarray(c_targets, dtype=np.int32)

        # GPU-ready static skeleton & beam transition tables
        self._gpu_cache: dict[str, dict] = {}

    def _build_static_dfs(self, nodes: np.ndarray) -> dict[str, np.ndarray]:
        node_set = set(int(x) for x in nodes)
        node_set.add(0)
        ch_adj: dict[int, list[int]] = {}
        for u in node_set:
            if u != 0:
                p = int(self.cat_parent[u])
                ch_adj.setdefault(p, []).append(u)
        stack = [(0, 0)]
        toks, pars, deps, cnodes = [], [], [], []
        while stack:
            u, p_dfs = stack.pop()
            idx = len(toks)
            toks.append(int(self.cat_token_id[u]))
            pars.append(0 if idx == 0 else p_dfs)
            deps.append(int(self.cat_depth[u]))
            cnodes.append(u)
            for c in sorted(ch_adj.get(u, []), reverse=True):
                stack.append((c, idx))
        return {
            "token_ids": np.asarray(toks, dtype=np.int32),
            "parents": np.asarray(pars, dtype=np.int32),
            "depths": np.asarray(deps, dtype=np.int32),
            "cat_nodes": np.asarray(cnodes, dtype=np.int32),
        }

    def stats(self) -> dict[str, Any]:
        return {
            "num_items": self.num_items,
            "num_internal_nodes_incl_root": self.num_cat_nodes,
            "num_internal_nodes_excl_root": self.num_cat_nodes - 1,
            "depth1_nodes": int((self.cat_depth == 1).sum()),
            "depth2_nodes": int((self.cat_depth == 2).sum()),
            "depth3_nodes": int((self.cat_depth == 3).sum()),
            "depth2_single_item_pct": round(100.0 * float((self.subtree_items[self.cat_depth == 2] == 1).mean()), 2),
            "depth3_single_item_pct": round(100.0 * float((self.subtree_items[self.cat_depth == 3] == 1).mean()), 2),
            "catalog_skeleton_nodes": int(len(self.catalog_skeleton_nodes)),
            "catalog_skeleton_excl_root": int(len(self.catalog_skeleton_nodes) - 1),
        }

    def build_gpu_tables(self, device: torch.device) -> dict:
        key = str(device)
        if key in self._gpu_cache:
            return self._gpu_cache[key]
        skel = self.full_skel_dfs
        skel_cat = skel["cat_nodes"]
        skel_par = skel["parents"]
        skel_dep = skel["depths"]
        n_skel = int(len(skel_cat))
        cat_to_skel = np.full(self.num_cat_nodes, -1, dtype=np.int32)
        for idx, u in enumerate(skel_cat):
            cat_to_skel[int(u)] = idx

        depth_tables = []
        for d in (1, 2, 3):
            idxs = np.nonzero(skel_dep == d)[0].astype(np.int64)
            pars = skel_par[idxs].astype(np.int64)
            codes = (self.cat_token_id[skel_cat[idxs]] - (d - 1) * CODEBOOK_SIZE).astype(np.int64)
            depth_tables.append((
                torch.from_numpy(idxs).to(device),
                torch.from_numpy(pars).to(device),
                torch.from_numpy(codes).to(device),
            ))

        item_dfs = np.empty(self.num_items, dtype=np.int64)
        item_code = np.empty(self.num_items, dtype=np.int64)
        for m in range(self.num_items):
            chosen_u, chosen_d = 0, 0
            for d in (3, 2, 1, 0):
                u = int(self.item_paths[m, d])
                if cat_to_skel[u] >= 0:
                    chosen_u, chosen_d = u, d
                    break
            item_dfs[m] = int(cat_to_skel[chosen_u])
            item_code[m] = int(self.item_sids[m, chosen_d])

        child_table = np.full((self.num_cat_nodes, CODEBOOK_SIZE), -1, dtype=np.int32)
        leaf_table = np.full((self.num_cat_nodes, CODEBOOK_SIZE), -1, dtype=np.int32)
        for u in range(self.num_cat_nodes):
            if self.cat_depth[u] < 3:
                for c, ch in self.children_map[u].items():
                    child_table[u, c] = ch
            else:
                for c, iid in self.d3_leaves[u].items():
                    leaf_table[u, c] = iid

        vocab_idx = skel_dep.astype(np.int64)[:, None] * CODEBOOK_SIZE + np.arange(CODEBOOK_SIZE, dtype=np.int64)[None, :]
        out = {
            "num_items": self.num_items,
            "n_skel": n_skel,
            "adm_mask": torch.from_numpy(self.adm_mask_local).to(device),
            "skel_adm_mask": torch.from_numpy(self.adm_mask_local[skel_cat]).to(device),
            "skel_depths": torch.from_numpy(skel_dep.astype(np.int64)).to(device),
            "skel_vocab_idx": torch.from_numpy(vocab_idx).to(device),
            "skel_depth_tables": depth_tables,
            "skel_item_dfs": torch.from_numpy(item_dfs).to(device),
            "skel_item_code": torch.from_numpy(item_code).to(device),
            "child_table": torch.from_numpy(child_table).to(device),
            "leaf_table": torch.from_numpy(leaf_table).to(device),
        }
        self._gpu_cache[key] = out
        return out

    def build_candidate_skeleton_dfs(self, cand_items: np.ndarray, *, max_nodes: int | None = None) -> dict[str, np.ndarray]:
        """Build DFS-preorder candidate trie (pass 1) with Sec. 3 chain pruning & optional draft-order cap M.

        When `max_nodes` (M) is set (Algorithm 2 line 1), iterates candidates in draft order and
        admits each candidate's deepest branching node + required ancestor connectors iff all new
        nodes fit within M. Always admits root (node 0).
        """
        admitted: set[int] = {0}
        for item in cand_items:
            ii = int(item)
            if ii < 0:
                continue
            path = self.item_paths[ii]
            target = 0
            for d in (3, 2, 1):
                if self.cat_is_branching[int(path[d])]:
                    target = int(path[d])
                    break
            if target == 0 or target in admitted:
                continue
            # Collect missing nodes along target -> ... -> root (connectors required for tree attn!)
            add: list[int] = []
            cur = target
            while cur != 0 and cur not in admitted:
                add.append(cur)
                cur = int(self.cat_parent[cur])
            if max_nodes is not None and len(admitted) + len(add) > max_nodes:
                continue
            admitted.update(add)
            if max_nodes is not None and len(admitted) >= max_nodes:
                break
        return self._build_static_dfs(np.asarray(sorted(admitted), dtype=np.int32))

    def build_incremental_fallback_dfs(self, new_nodes: list[int], already_fed: set[int]) -> dict[str, Any]:
        """Order newly fed nodes + any un-fed connectors into DFS preorder with parent refs into
        `already_fed` (cached KV) OR earlier positions in this pass.

        Returns dict with token_ids, depths, cat_nodes, and local_parent_ref (either >=0 index inside
        `cat_nodes` or -(existing_cat_node + 1) pointing to an already-cached node in KV).
        """
        need: set[int] = set()
        for u in new_nodes:
            cur = int(u)
            while cur != 0 and cur not in already_fed and cur not in need:
                need.add(cur)
                cur = int(self.cat_parent[cur])
        if not need:
            return {"cat_nodes": np.empty(0, dtype=np.int32), "token_ids": np.empty(0, dtype=np.int32),
                    "depths": np.empty(0, dtype=np.int32), "parent_cat": np.empty(0, dtype=np.int32)}
        # Build forest roots (nodes whose parent is already in already_fed) in sorted order, DFS each
        ch_adj: dict[int, list[int]] = {}
        roots: list[int] = []
        for u in sorted(need):
            p = int(self.cat_parent[u])
            if p in need:
                ch_adj.setdefault(p, []).append(u)
            else:
                roots.append(u)
        toks, deps, cnodes, pcats = [], [], [], []
        stack = [(r, int(self.cat_parent[r])) for r in reversed(roots)]
        while stack:
            u, pcat = stack.pop()
            cnodes.append(u)
            toks.append(int(self.cat_token_id[u]))
            deps.append(int(self.cat_depth[u]))
            pcats.append(pcat)
            for c in sorted(ch_adj.get(u, []), reverse=True):
                stack.append((c, u))
        return {
            "cat_nodes": np.asarray(cnodes, dtype=np.int32),
            "token_ids": np.asarray(toks, dtype=np.int32),
            "depths": np.asarray(deps, dtype=np.int32),
            "parent_cat": np.asarray(pcats, dtype=np.int32),
        }


def eq1_constrained_log_softmax_f64(
    logits: torch.Tensor,
    depths: torch.Tensor,
    cat_nodes: torch.Tensor,
    adm_mask_t: torch.Tensor,
    *,
    temperature: float = 1.0,
) -> np.ndarray:
    """Exact Eq. 1 child-only constrained log-softmax computed in float64."""
    n = int(logits.shape[0])
    idx = depths.long()[:, None] * CODEBOOK_SIZE + torch.arange(CODEBOOK_SIZE, device=logits.device)[None, :]
    sub = torch.gather(logits.double(), 1, idx)
    if temperature != 1.0:
        sub = sub / float(temperature)
    adm = adm_mask_t[cat_nodes.long()]
    sub_m = sub.masked_fill(~adm, -1e300)
    lps = sub_m - torch.logsumexp(sub_m, dim=1, keepdim=True)
    lps = torch.where(adm, lps, torch.full_like(lps, -1e300))
    return lps.cpu().numpy()


def apply_temperature_to_lps(lps_f64: np.ndarray, adm_mask: np.ndarray, cat_nodes: np.ndarray | None, temperature: float) -> np.ndarray:
    """Apply Eq. 1 per-prefix temperature renormalization to precomputed [N_nodes, 256] log-probs."""
    if temperature == 1.0:
        return lps_f64
    adm = adm_mask if cat_nodes is None else adm_mask[cat_nodes]
    scaled = np.where(adm, lps_f64 / float(temperature), -1e300)
    mx = np.max(scaled, axis=1, keepdims=True)
    lse = mx + np.log(np.sum(np.exp(scaled - mx), axis=1, keepdims=True))
    return np.where(adm, scaled - lse, -1e300)


@torch.no_grad()
def exhaustive_score_all_nodes(
    model,
    trie: CatalogTrieV2,
    prefix_ids: torch.Tensor,
    *,
    temperature: float = 1.0,
) -> tuple[np.ndarray, list[tuple[int, float]]]:
    """Exhaustive FP32 (allow_tf32=False) forward over ALL catalog trie nodes.

    Returns:
        lps_all: [num_cat_nodes, 256] float64 log-prob table indexed by catalog node id `u`!
        model_k_all: all items sorted descending by exact probability (tie-break item_id asc).
    """
    prev_mm = torch.backends.cuda.matmul.allow_tf32
    prev_cn = torch.backends.cudnn.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    try:
        device = prefix_ids.device
        assert prefix_ids.ndim == 1
        P = int(prefix_ids.shape[0])
        k_prefs, v_prefs = model.prefill_kv(prefix_ids.unsqueeze(0))
        fd = trie.full_trie_dfs
        n = int(len(fd["token_ids"]))
        tok_t = torch.from_numpy(fd["token_ids"]).to(device, dtype=torch.long).unsqueeze(0)
        pos_t = torch.from_numpy(P + fd["depths"]).to(device, dtype=torch.long).unsqueeze(0)
        dep_t = torch.from_numpy(fd["depths"]).to(device, dtype=torch.int32)
        cat_t = torch.from_numpy(fd["cat_nodes"]).to(device, dtype=torch.int32)
        adm_t = torch.from_numpy(trie.adm_mask_local).to(device)

        # Build exact boolean mask [1, 1, n, P+n] using parent hops (max depth 3!)
        par = torch.from_numpy(fd["parents"]).to(device, dtype=torch.long)
        p0 = torch.arange(n, device=device)
        p1 = par
        p2 = par[p1]
        p3 = par[p2]
        m = torch.zeros((1, 1, n, P + n), dtype=torch.bool, device=device)
        m[:, :, :, :P] = True
        for a in (p0, p1, p2, p3):
            m[0, 0, p0, P + a] = True

        def _attn(li, q, k, v):
            kf = torch.cat([k_prefs[li], k.transpose(1, 2)], dim=2)
            vf = torch.cat([v_prefs[li], v.transpose(1, 2)], dim=2)
            ao = torch.nn.functional.scaled_dot_product_attention(q.transpose(1, 2), kf, vf, attn_mask=m)
            return ao.transpose(1, 2)

        logits = model.forward_tree_with_kv(tok_t, pos_t, _attn).squeeze(0)
        lps_dfs = eq1_constrained_log_softmax_f64(logits, dep_t, cat_t, adm_t, temperature=temperature)
        lps_all = np.full((trie.num_cat_nodes, CODEBOOK_SIZE), -1e300, dtype=np.float64)
        lps_all[fd["cat_nodes"]] = lps_dfs

        # Exact item log-probs over ALL M items
        scores = np.zeros(trie.num_items, dtype=np.float64)
        for d in range(4):
            u = trie.item_paths[:, d]
            c = trie.item_sids[:, d]
            scores += lps_all[u, c]
        order = np.lexsort((np.arange(trie.num_items), -scores))
        ranked = [(int(i), float(math.exp(scores[i]))) for i in order]
        return lps_all, ranked
    finally:
        torch.backends.cuda.matmul.allow_tf32 = prev_mm
        torch.backends.cudnn.allow_tf32 = prev_cn


def exact_items_from_table(lps_all: np.ndarray, trie: CatalogTrieV2, k: int = 10) -> tuple[list[int], np.ndarray]:
    """Compute exact Model-K and full probability vector from precomputed [num_cat_nodes, 256] log-prob table."""
    log_p = np.zeros(trie.num_items, dtype=np.float64)
    for d in range(4):
        log_p += lps_all[trie.item_paths[:, d], trie.item_sids[:, d]]
    probs = np.exp(log_p)
    order = np.lexsort((np.arange(trie.num_items), -probs))
    return order[:k].astype(int).tolist(), probs


def _update_state_with_fed_nodes(
    trie: CatalogTrieV2,
    new_nodes: list[int],
    lps_by_cat: dict[int, np.ndarray],
    fed_set: set[int],
    node_prob: dict[int, float],
    exact_scores: dict[int, float],
    frontier: dict[int, float],
) -> None:
    """Process newly fed internal nodes into exact scores E_r and frontier F_r (Alg. 1 + Sec. 3 chain rule #2).

    Parents MUST already be in `fed_set` (guaranteed by topological / DFS ordering).
    """
    # Sort by depth so parents always precede children
    for u in sorted(new_nodes, key=lambda x: int(trie.cat_depth[x])):
        u = int(u)
        if u in fed_set:
            continue
        p_u = 1.0 if u == 0 else node_prob[u]
        fed_set.add(u)
        frontier.pop(u, None)
        row_lp = lps_by_cat[u]
        s0, s1 = int(trie.child_offsets[u]), int(trie.child_offsets[u + 1])
        for kk in range(s0, s1):
            c = int(trie.child_codes[kk])
            ti = int(trie.child_targets[kk])
            pc = p_u * math.exp(float(row_lp[c]))
            if ti < 0:
                iid = -ti - 1
                exact_scores[iid] = pc
            elif ti not in fed_set:
                node_prob[ti] = pc
                ci = int(trie.chain_item[ti])
                if ci >= 0:
                    # Section 3 chain rule #2: free single-item resolution (zero tokens!)
                    exact_scores[ci] = pc
                else:
                    frontier[ti] = pc


def _topk_and_sk(exact_scores: dict[int, float], K: int) -> tuple[list[tuple[int, float]], float]:
    items = sorted(exact_scores.items(), key=lambda x: (-x[1], x[0]))
    top = items[:K]
    sK = top[K - 1][1] if len(top) >= K else 0.0
    return top, sK


def compute_round_bound_star(
    trie: CatalogTrieV2,
    open_list: list[tuple[int, float]],
    t: float,
    M: int,
) -> tuple[int, int, int, list[tuple[int, int, int]]]:
    """Compute exact R*(t) (Eq. 5) and optimal (m*, S*, per-prefix plan (f, ell_f, k_f)).

    Tie-breaking per Section 4: among caps `m` attaining minimum `R*(t)`, choose the one with
    smallest `S + m * M` (forces least speculation!).
    """
    max_m = trie.L - 2
    if not open_list:
        return 0, 0, 0, []
    # Only prefixes strictly above t are open (p(f) > t)
    active = []
    for f, pf in open_list:
        if pf > t:
            kf = min(int(math.floor(pf / t)), int(trie.K_f[f]))
            if kf >= 1:
                active.append((f, pf, kf))
    if not active:
        return 0, 0, 0, []

    best_r = 10**9
    best_tie = 10**18
    best_m = 0
    best_S = 0
    for m in range(max_m + 1):
        S_m = 0
        for f, _, kf in active:
            S_m += int(trie.plan_min_tables[f][m, kf - 1])
        r_m = math.ceil(S_m / M) + m
        tie_m = S_m + m * M
        if (r_m < best_r) or (r_m == best_r and tie_m < best_tie):
            best_r = r_m
            best_tie = tie_m
            best_m = m
            best_S = S_m

    # Recover per-prefix plan ell_f <= best_m achieving minimal S_ell(f, kf)
    plans = []
    for f, pf, kf in active:
        tbl = trie.plan_cost_tables[f]
        ell_best = 0
        cost_best = int(tbl[0, kf - 1])
        for ell in range(1, best_m + 1):
            c_e = int(tbl[ell, kf - 1])
            if c_e < cost_best:
                cost_best = c_e
                ell_best = ell
        plans.append((f, ell_best, kf))
    return best_r, best_m, best_S, plans


def compute_announced_delta_exact(
    trie: CatalogTrieV2,
    frontier: dict[int, float],
    sK: float,
    M: int,
    y_rem: int,
) -> dict[str, Any]:
    """Appendix C exact breakpoint search for δ*(M, Y) (Eq. 6) and Y_min(M).

    Handles Assumption A5 (< K scored items => sK <= 0) conservatively by returning δ* = +inf.
    """
    if not frontier:
        return {"delta_star": 0.0, "Y_min_rem": 0, "n_breakpoints": 0, "m_star": 0, "S_star": 0, "plans": [], "a5_violated": False}
    if sK <= 0.0:
        return {"delta_star": float("inf"), "Y_min_rem": trie.L - 1, "n_breakpoints": 0, "m_star": trie.L - 2, "S_star": 0, "plans": [], "a5_violated": True}

    open_list = [(f, pf) for f, pf in frontier.items() if pf > sK]
    if not open_list:
        return {"delta_star": 0.0, "Y_min_rem": 0, "n_breakpoints": 0, "m_star": 0, "S_star": 0, "plans": [], "a5_violated": False}

    # Exact Y_min_rem at t = sK (exactness δ = 0)
    r_exact, m_ex, S_ex, pl_ex = compute_round_bound_star(trie, open_list, sK, M)
    if r_exact <= y_rem:
        return {"delta_star": 0.0, "Y_min_rem": r_exact, "n_breakpoints": 0, "m_star": m_ex, "S_star": S_ex, "plans": pl_ex, "a5_violated": False}

    # Build exact sorted breakpoints B from Eq. 8 (plus max_p to guarantee feasibility)
    bps = set()
    max_p = 0.0
    for f, pf in open_list:
        max_p = max(max_p, pf)
        bps.add(pf)
        kf_max = int(trie.K_f[f])
        for k in range(1, kf_max + 1):
            val = pf / k
            if val >= sK:
                bps.add(val)
    bp_sorted = sorted(bps)
    # Binary search for smallest bp whose strict threshold t_eps = nextafter(bp, +inf) fits y_rem
    lo, hi = 0, len(bp_sorted) - 1
    while lo < hi:
        mid = (lo + hi) // 2
        t_test = float(np.nextafter(bp_sorted[mid], np.inf))
        r_mid, _, _, _ = compute_round_bound_star(trie, open_list, t_test, M)
        if r_mid <= y_rem:
            hi = mid
        else:
            lo = mid + 1
    t_inf = float(bp_sorted[lo])
    t_valid = float(np.nextafter(t_inf, np.inf))
    r_v, m_v, S_v, pl_v = compute_round_bound_star(trie, open_list, t_valid, M)
    # Guard floating-point rounding conservatively
    if r_v > y_rem:
        t_valid = float(np.nextafter(max_p, np.inf))
        r_v, m_v, S_v, pl_v = compute_round_bound_star(trie, open_list, t_valid, M)
    delta_star = max(0.0, t_valid / sK - 1.0)
    return {
        "delta_star": delta_star,
        "t_valid": t_valid,
        "Y_min_rem": r_exact,
        "n_breakpoints": len(bp_sorted),
        "m_star": m_v,
        "S_star": S_v,
        "plans": pl_v,
        "a5_violated": False,
    }


def run_algorithm1_replay(
    trie: CatalogTrieV2,
    lps_all: np.ndarray,
    cand_items: np.ndarray,
    *,
    K: int = 10,
    fallback_mode: str = "levelwise",
    max_passes: int | None = None,
    max_nodes_per_pass: int | None = None,
) -> dict[str, Any]:
    """Faithful Algorithm 1 replay on precomputed [num_cat_nodes, 256] log-prob table.

    `fallback_mode="levelwise"`: PRIMARY unbudgeted policy with ALL 3 Section-3 chain rules
        (pass-1 chain pruning, free chain frontier resolution, unary-run jump to next branching node).
    `fallback_mode="skeleton"`: Section-3 skeleton round (at most 2 passes total).
    `max_nodes_per_pass` (M) + `max_passes` (Y): implements the *unplanned* budget control
        (Appendix D: heaviest open prefixes first, one level per round, no schedule/speculation).
    """
    assert fallback_mode in ("levelwise", "skeleton")
    max_p = max_passes if max_passes is not None else (2 if fallback_mode == "skeleton" else trie.L)

    p1_dfs = trie.build_candidate_skeleton_dfs(cand_items, max_nodes=max_nodes_per_pass)
    p1_nodes = [int(u) for u in p1_dfs["cat_nodes"]]
    fed_set: set[int] = set()
    node_prob: dict[int, float] = {0: 1.0}
    exact_scores: dict[int, float] = {}
    frontier: dict[int, float] = {}
    lps_view = {u: lps_all[u] for u in p1_nodes}
    _update_state_with_fed_nodes(trie, p1_nodes, lps_view, fed_set, node_prob, exact_scores, frontier)

    pass_node_counts = [len(p1_nodes)]
    top, sK = _topk_and_sk(exact_scores, K)
    U = max(frontier.values()) if frontier else 0.0
    certified_pass1 = (len(top) >= K) and (sK >= U)
    tie_detected = False
    if frontier and len(top) >= K and abs(sK - U) == 0.0:
        tie_detected = True

    for r in range(max_p - 1):
        open_items = sorted([(f, pf) for f, pf in frontier.items() if pf > sK], key=lambda x: (-x[1], x[0]))
        if not open_items and len(top) >= K:
            break
        if not open_items:
            break
        batch: list[int] = []
        batch_set: set[int] = set()
        if fallback_mode == "skeleton":
            for f, _ in open_items:
                add = [w for w in trie.skel_subtree_nodes[f] if w not in fed_set and w not in batch_set]
                if max_nodes_per_pass is not None and len(batch) + len(add) > max_nodes_per_pass:
                    continue
                batch.extend(add)
                batch_set.update(add)
        else:
            # Level-wise with Section-3 chain rule #3 (unary jump down to next branching node)
            for f, _ in open_items:
                # Note: include unary connector nodes leading from f to next branching node!
                run = trie.unary_jump_path[f]
                add = [w for w in run if w not in fed_set and w not in batch_set]
                if max_nodes_per_pass is not None and len(batch) + len(add) > max_nodes_per_pass:
                    continue
                batch.extend(add)
                batch_set.update(add)
        if not batch:
            break
        for u in batch:
            lps_view[u] = lps_all[u]
        _update_state_with_fed_nodes(trie, batch, lps_view, fed_set, node_prob, exact_scores, frontier)
        pass_node_counts.append(len(batch))
        top, sK = _topk_and_sk(exact_scores, K)
        U = max(frontier.values()) if frontier else 0.0

    U = max(frontier.values()) if frontier else 0.0
    certified = (len(top) >= K) and (sK >= U)
    realized_gap = max(0.0, (U / sK - 1.0)) if sK > 0 else float("inf")
    return {
        "top_k": [iid for iid, _ in top],
        "top_scores": [sc for _, sc in top],
        "sK": sK,
        "U": U,
        "certified": bool(certified),
        "certified_pass1": bool(certified_pass1),
        "passes": len(pass_node_counts),
        "pass_node_counts": pass_node_counts,
        "total_nodes": sum(pass_node_counts),
        "fallback_nodes": sum(pass_node_counts[1:]),
        "realized_gap": realized_gap,
        "tie_detected": tie_detected,
        "n_scored": len(exact_scores),
    }


def _select_budget_batch(
    trie: CatalogTrieV2,
    open_target: list[tuple[int, float]],
    plans: list[tuple[int, int, int]],
    x_r: int,
    M: int,
    fed_set: set[int],
) -> tuple[list[int], int]:
    """Algorithm 2 Lines 6-7: select heaviest open prefixes, satisfy schedule x_r with plan-0
    speculative skeleton nodes (displacing lightest non-pool open prefixes if needed), then fill
    remaining free slots with further speculative skeleton nodes. Preserves parent connectors!
    """
    # Map pool prefix set and plan-0 speculative nodes (excluding already-fed and root-of-open)
    pool_roots = {f for f, _, _ in plans}
    plan0_roots = [f for f, ell, _ in plans if ell == 0]
    # Also note: for open prefixes in plan 0, their full skeleton S(f) is in the pool;
    # keep parents before children when admitting speculative nodes so tree attn stays valid!
    spec_candidates: list[int] = []
    seen_spec: set[int] = set()
    # Order plan-0 roots by heaviest frontier prob first
    prob_map = dict(open_target)
    for f in sorted(plan0_roots, key=lambda x: (-prob_map.get(x, 0.0), x)):
        for w in trie.skel_subtree_nodes[f]:
            if w != f and w not in fed_set and w not in seen_spec:
                spec_candidates.append(w)
                seen_spec.add(w)
    # Build helper: total missing nodes (including un-fed connectors inside a unary run)
    def missing_chain(node: int, cur_set: set[int]) -> list[int]:
        out = []
        c = node
        while c != 0 and c not in fed_set and c not in cur_set:
            out.append(c)
            c = int(trie.cat_parent[c])
        out.reverse()
        return out

    # Line 6: heaviest open prefixes (target threshold), up to M (atomic with unary run if fits!)
    in_pool_selected: list[list[int]] = []
    out_pool_selected: list[list[int]] = []
    selected_set: set[int] = set()
    ordered_open = sorted(open_target, key=lambda x: (-x[1], x[0]))
    for f, _ in ordered_open:
        add = missing_chain(f, selected_set)
        if not add:
            continue
        if len(selected_set) + len(add) <= M:
            selected_set.update(add)
            if f in pool_roots:
                in_pool_selected.append(add)
            else:
                out_pool_selected.append(add)

    # Count current pool nodes in batch (open prefixes in pool_roots + their connectors)
    pool_node_set = set(pool_roots) | seen_spec
    n_pool = sum(1 for u in selected_set if u in pool_node_set)

    # Line 7: add speculative pool nodes until n_pool >= x_r, displacing lightest out-of-pool prefixes
    n_spec_added = 0
    def _rebuild_without_last_out():
        # Pop lightest out-of-pool chunk (recompute selected_set safely)
        if not out_pool_selected:
            return False
        out_pool_selected.pop()
        return True

    for w in spec_candidates:
        if n_pool >= x_r:
            break
        add = missing_chain(w, selected_set)
        if not add:
            continue
        while len(selected_set) + len(add) > M and _rebuild_without_last_out():
            # Rebuild selected_set from in_pool + remaining out_pool + already added spec
            new_s: set[int] = set()
            for ch in in_pool_selected:
                new_s.update(ch)
            for ch in out_pool_selected:
                new_s.update(ch)
            selected_set.intersection_update(pool_node_set | new_s)
            selected_set.update(new_s)
        if len(selected_set) + len(add) <= M:
            selected_set.update(add)
            n_pool = sum(1 for u in selected_set if u in pool_node_set)
            n_spec_added += len(add)

    # Fill remaining free slots with further speculative nodes from plan-0 roots
    for w in spec_candidates:
        if len(selected_set) >= M:
            break
        add = missing_chain(w, selected_set)
        if not add:
            continue
        if len(selected_set) + len(add) <= M:
            selected_set.update(add)
            n_spec_added += len(add)

    return sorted(selected_set), n_spec_added


def run_budget_sidecar_replay(
    trie: CatalogTrieV2,
    lps_all: np.ndarray,
    cand_items: np.ndarray,
    *,
    K: int = 10,
    M: int = 256,
    Y: int = 4,
    delta_t: float = 0.0,
) -> dict[str, Any]:
    """Faithful Algorithm 2 (`BUDGET-SIDECAR`) replay on precomputed [num_cat_nodes, 256] log-probs."""
    assert M >= 1 and Y >= 1 and delta_t >= 0.0

    # Line 1: first pass over candidate trie, at most M skeleton members in draft order
    p1_dfs = trie.build_candidate_skeleton_dfs(cand_items, max_nodes=M)
    p1_nodes = [int(u) for u in p1_dfs["cat_nodes"]]
    assert len(p1_nodes) <= M

    fed_set: set[int] = set()
    node_prob: dict[int, float] = {0: 1.0}
    exact_scores: dict[int, float] = {}
    frontier: dict[int, float] = {}
    lps_view = {u: lps_all[u] for u in p1_nodes}
    _update_state_with_fed_nodes(trie, p1_nodes, lps_view, fed_set, node_prob, exact_scores, frontier)

    pass_node_counts = [len(p1_nodes)]
    spec_node_counts = [0]
    top, sK = _topk_and_sk(exact_scores, K)

    # Line 2: announce factor 1 + max(delta*(M, Y), delta_t) and Y_min(M) for exactness
    ann0 = compute_announced_delta_exact(trie, frontier, sK, M, y_rem=Y - 1)
    delta_star_0 = ann0["delta_star"]
    announced_delta = max(delta_star_0, delta_t)
    delta_history = [delta_star_0]
    y_min_M = (1 + ann0["Y_min_rem"]) if not ann0["a5_violated"] else None
    monotone_ok = True

    # Lines 3-9: fallback rounds r = 0 .. Y - 2
    for r in range(Y - 1):
        t_target = (1.0 + delta_t) * sK
        open_target = [(f, pf) for f, pf in frontier.items() if pf > t_target]
        if not open_target and len(top) >= K:
            break
        if not open_target:
            break
        y_rem = Y - 1 - r
        # Line 5: re-plan from F_r
        plan_r = compute_announced_delta_exact(trie, frontier, sK, M, y_rem=y_rem)
        d_r = plan_r["delta_star"]
        if d_r > delta_history[-1] + 1e-12:
            monotone_ok = False
        delta_history.append(d_r)
        Delta_r = max(d_r, delta_t)
        if math.isinf(Delta_r):
            # Conservative A5 fallback: expand heaviest open prefixes up to M
            batch, n_spec = _select_budget_batch(trie, open_target, [], 0, M, fed_set)
        else:
            t_in_force = (1.0 + Delta_r) * sK
            open_force = [(f, pf) for f, pf in frontier.items() if pf > t_in_force]
            _, m_r, S_r, plans_r = compute_round_bound_star(trie, open_force, t_in_force, M)
            # Eq. 4: schedule x_r = S - (y_rem - 1 - m) * M
            x_r = max(0, min(M, S_r - (y_rem - 1 - m_r) * M))
            batch, n_spec = _select_budget_batch(trie, open_target, plans_r, x_r, M, fed_set)
        if not batch:
            break
        assert len(batch) <= M, f"node budget exceeded: {len(batch)} > {M}"
        for u in batch:
            lps_view[u] = lps_all[u]
        _update_state_with_fed_nodes(trie, batch, lps_view, fed_set, node_prob, exact_scores, frontier)
        pass_node_counts.append(len(batch))
        spec_node_counts.append(n_spec)
        top, sK = _topk_and_sk(exact_scores, K)

    U = max(frontier.values()) if frontier else 0.0
    certified_exact = (len(top) >= K) and (sK >= U)
    certified_target = (len(top) >= K) and (U <= (1.0 + delta_t) * sK)
    realized_gap = max(0.0, (U / sK - 1.0)) if sK > 0 else float("inf")
    assert len(pass_node_counts) <= Y

    return {
        "top_k": [iid for iid, _ in top],
        "top_scores": [sc for _, sc in top],
        "sK": sK,
        "U": U,
        "certified_exact": bool(certified_exact),
        "certified_target": bool(certified_target),
        "passes": len(pass_node_counts),
        "pass_node_counts": pass_node_counts,
        "spec_node_counts": spec_node_counts,
        "total_nodes": sum(pass_node_counts),
        "announced_delta": announced_delta,
        "delta_star_0": delta_star_0,
        "Y_min_M": y_min_M,
        "delta_history": delta_history,
        "monotone_ok": bool(monotone_ok),
        "realized_gap": realized_gap,
        "a5_violated": bool(ann0["a5_violated"]),
        "n_scored": len(exact_scores),
    }


def check_per_rank_factor(returned_items: list[int], exact_probs: np.ndarray, K: int, delta: float) -> tuple[bool, float]:
    """Verify Proposition 2 / Theorem 2 per-rank bound against exhaustive exact probabilities.

    Returns (all_ranks_ok, max_observed_rank_ratio_minus_1).
    """
    if math.isinf(delta):
        return True, 0.0
    order = np.lexsort((np.arange(len(exact_probs)), -exact_probs))[:K]
    p_star = exact_probs[order]
    max_r = 0.0
    ok = True
    tol = 1e-9
    for r in range(K):
        p_ret = float(exact_probs[returned_items[r]]) if r < len(returned_items) else 0.0
        p_st = float(p_star[r])
        if p_ret <= 0.0:
            if p_st > 0.0:
                return False, float("inf")
            continue
        ratio = p_st / p_ret - 1.0
        max_r = max(max_r, ratio)
        if p_st > (1.0 + delta + tol) * p_ret:
            ok = False
    return ok, max(0.0, max_r)


@torch.no_grad()
def fit_implicit_als_gpu(
    train_seqs: list[list[int]],
    num_items: int,
    *,
    factors: int = 64,
    alpha: float = 40.0,
    reg_lambda: float = 0.1,
    n_sweeps: int = 15,
    seed: int = 202601,
) -> tuple[np.ndarray, np.ndarray]:
    """Exact Hu-Koren-Volinsky implicit weighted ALS strictly on train_seqs (s[1..n-2]).

    Returns (user_factors [n_users, factors], item_factors [num_items, factors]) float32.
    """
    n_users = len(train_seqs)
    device = torch.device("cuda")
    torch.manual_seed(seed)
    X = torch.randn((n_users, factors), device=device, dtype=torch.float32) * 0.01
    Y = torch.randn((num_items, factors), device=device, dtype=torch.float32) * 0.01
    eye = torch.eye(factors, device=device, dtype=torch.float32) * reg_lambda

    # Build adjacency lists on CPU as compact CSR tensors
    u_rows, i_cols = [], []
    for u, seq in enumerate(train_seqs):
        for it in set(seq):
            u_rows.append(u)
            i_cols.append(it)
    u_t = torch.tensor(u_rows, device=device, dtype=torch.long)
    i_t = torch.tensor(i_cols, device=device, dtype=torch.long)

    # Vectorized chunked weighted ALS update (exact normal equations!)
    def _solve_side(A_fixed: torch.Tensor, row_idx: torch.Tensor, col_idx: torch.Tensor, n_rows: int, chunk: int = 512) -> torch.Tensor:
        AtA = A_fixed.T @ A_fixed + eye  # [F, F]
        out = torch.empty((n_rows, factors), device=device, dtype=torch.float32)
        # Sort by row_idx once for contiguous slicing
        order = torch.argsort(row_idx)
        r_s = row_idx[order]
        c_s = col_idx[order]
        counts = torch.bincount(r_s, minlength=n_rows)
        offs = torch.zeros(n_rows + 1, device=device, dtype=torch.long)
        offs[1:] = torch.cumsum(counts, dim=0)
        offs_cpu = offs.cpu().tolist()
        for r0 in range(0, n_rows, chunk):
            r1 = min(n_rows, r0 + chunk)
            B = r1 - r0
            G = AtA.unsqueeze(0).expand(B, factors, factors).clone()
            rhs = torch.zeros((B, factors), device=device, dtype=torch.float32)
            # Build flat batch indices in one slice
            p0, p1 = offs_cpu[r0], offs_cpu[r1]
            if p1 > p0:
                rb = r_s[p0:p1] - r0
                cb = c_s[p0:p1]
                af = A_fixed[cb]  # [nnz, F]
                # Scatter-add (1 + alpha) * af into rhs
                rhs.index_add_(0, rb, af * (1.0 + alpha))
                # Scatter-add alpha * af af^T into G
                outer = (af.unsqueeze(2) * af.unsqueeze(1)) * alpha  # [nnz, F, F]
                G.index_add_(0, rb, outer)
            out[r0:r1] = torch.linalg.solve(G, rhs.unsqueeze(-1)).squeeze(-1)
        return out

    # Pre-sort edges once outside loop for speed
    u_ord = torch.argsort(u_t)
    i_ord = torch.argsort(i_t)
    u_ru, u_ci = u_t[u_ord], i_t[u_ord]
    i_ri, i_cu = i_t[i_ord], u_t[i_ord]
    for sw in range(n_sweeps):
        X = _solve_side(Y, u_ru, u_ci, n_users, chunk=256)
        Y = _solve_side(X, i_ri, i_cu, num_items, chunk=256)
    return X.cpu().numpy(), Y.cpu().numpy()
