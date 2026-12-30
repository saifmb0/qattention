"""Fast compiled C builder for SIDECAR chain-pruned candidate tries (arXiv:2611.32855 Sec. 3).

Compiles `src/pragmatic/sidecar_trie_c.c` via gcc into `.cache/work_tmp/torch_ext/libsidecar_trie.so`
and loads it through ctypes for zero-overhead batched DFS trie + ancestor-table construction.
"""
from __future__ import annotations

import ctypes
import os
import subprocess
from pathlib import Path

import numpy as np


BOS_TOKEN_ID = 1024
PAD_TOKEN_ID = 1025
CODEBOOK_SIZE = 256
VOCAB_SIZE = 4 * CODEBOOK_SIZE + 4  # 1028


def _ensure_compiled() -> Path:
    repo_root = Path(__file__).resolve().parents[2]
    src_path = repo_root / "src" / "pragmatic" / "sidecar_trie_c.c"
    ext_dir = Path(os.environ.get("TORCH_EXTENSIONS_DIR", str(repo_root / ".cache" / "work_tmp" / "torch_ext")))
    ext_dir.mkdir(parents=True, exist_ok=True)
    tmp_dir = Path(os.environ.get("TMPDIR", str(repo_root / ".cache" / "work_tmp" / "tmp")))
    tmp_dir.mkdir(parents=True, exist_ok=True)
    so_path = ext_dir / "libsidecar_trie_omp.so"
    if (not so_path.exists()) or (src_path.stat().st_mtime > so_path.stat().st_mtime):
        env = os.environ.copy()
        env["TMPDIR"] = str(tmp_dir)
        env["TEMP"] = str(tmp_dir)
        env["TMP"] = str(tmp_dir)
        subprocess.check_call(
            ["gcc", "-O3", "-march=native", "-fopenmp", "-shared", "-fPIC", str(src_path), "-o", str(so_path)],
            env=env,
        )
    return so_path


def _load_lib():
    lib = ctypes.CDLL(str(_ensure_compiled()))
    i32p = ctypes.POINTER(ctypes.c_int32)
    f32p = ctypes.POINTER(ctypes.c_float)
    lib.sidecar_ctx_create.argtypes = [
        ctypes.c_int32, ctypes.c_int32,
        i32p, i32p, i32p, i32p, i32p, i32p, i32p, ctypes.c_int32,
    ]
    lib.sidecar_ctx_create.restype = ctypes.c_void_p
    lib.sidecar_ctx_destroy.argtypes = [ctypes.c_void_p]
    lib.sidecar_ctx_destroy.restype = None
    lib.sidecar_build_draft_batch.argtypes = [
        ctypes.c_void_p,
        ctypes.c_int32, ctypes.c_int32, i32p, ctypes.c_int32,
        ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32,
        i32p, i32p, i32p, i32p, i32p, i32p,
    ]
    lib.sidecar_build_draft_batch.restype = ctypes.c_int32
    lib.sidecar_build_nodes_batch.argtypes = [
        ctypes.c_void_p,
        ctypes.c_int32, i32p, i32p, ctypes.c_int32,
        ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32,
        i32p, i32p, i32p, i32p, i32p, i32p,
    ]
    lib.sidecar_build_nodes_batch.restype = ctypes.c_int32
    f64p = ctypes.POINTER(ctypes.c_double)
    lib.sidecar_certify_seq.argtypes = [
        ctypes.c_void_p,
        ctypes.c_int32, ctypes.c_int32,
        f64p, i32p, i32p, i32p,
        i32p, i32p, i32p, i32p,
        ctypes.c_int32,
        f64p, i32p, f64p, ctypes.c_int32,
        i32p, f64p, i32p,
        i32p, ctypes.c_int32, i32p,
        i32p, f64p, ctypes.c_int32, i32p,
    ]
    lib.sidecar_certify_seq.restype = ctypes.c_int32
    lib.sidecar_certify_batch_omp.argtypes = [
        ctypes.c_void_p,
        ctypes.c_int32, i32p, ctypes.c_int32,
        f32p, i32p, i32p, i32p,
        i32p, i32p, i32p, i32p,
        ctypes.c_int32, ctypes.c_int32, ctypes.c_int32,
        i32p, f64p, i32p,
        i32p, i32p,
        i32p, f64p, i32p,
    ]
    lib.sidecar_certify_batch_omp.restype = ctypes.c_int32
    return lib


class SidecarCatalogTrie:
    """Exact 4-level SID catalog trie with Section-3 chain metadata and C DFS builder."""

    def __init__(self, item_sids: np.ndarray):
        """item_sids: [num_items, 4] int32 with codes in [0, 256) per level."""
        assert item_sids.ndim == 2 and item_sids.shape[1] == 4
        item_sids = np.ascontiguousarray(item_sids, dtype=np.int32)
        self.item_sids = item_sids
        self.num_items = item_sids.shape[0]
        # Disjoint vocab token ids per level: [0..255], [256..511], [512..767], [768..1023]
        self.item_tok_ids = item_sids + np.array([0, 256, 512, 768], dtype=np.int32)[None, :]

        # Build internal nodes (depths 0..3)
        cat_depth = [0]
        cat_tok = [BOS_TOKEN_ID]
        cat_parent = [0]
        # Map (depth, parent_id, code) -> child internal node id
        children_map: list[dict[int, int]] = [{}]
        # For depth-3 nodes, map c3 -> item_id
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
            assert c3 not in d3_leaves[cur], f"duplicate SID detected for item {item_id}"
            d3_leaves[cur][c3] = item_id

        self.num_cat_nodes = len(cat_depth)
        self.cat_depth = np.asarray(cat_depth, dtype=np.int32)
        self.cat_token_id = np.asarray(cat_tok, dtype=np.int32)
        self.cat_parent = np.asarray(cat_parent, dtype=np.int32)
        self.item_paths = item_paths
        self.children_map = children_map
        self.d3_leaves = d3_leaves

        # Compute number of admissible children & single-item chain resolution per node
        cat_nchildren = np.zeros(self.num_cat_nodes, dtype=np.int32)
        chain_item = np.full(self.num_cat_nodes, -1, dtype=np.int32)
        for u in range(self.num_cat_nodes):
            if self.cat_depth[u] < 3:
                cat_nchildren[u] = len(children_map[u])
            else:
                cat_nchildren[u] = len(d3_leaves[u])
        self.cat_nchildren = cat_nchildren
        self.cat_is_branching = (cat_nchildren >= 2).astype(np.int32)
        # Root is always branching/fed; compute exact subtree item count bottom-up
        subtree_items = np.zeros(self.num_cat_nodes, dtype=np.int32)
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
        self.chain_item = chain_item  # >= 0 iff subtree holds exactly ONE item!

        # Build flat CSR of admissible child codes (local code 0..255) and child targets
        # For depth < 3: target >= 0 is internal child node id.
        # For depth == 3: target = -(item_id + 1) < 0.
        child_offsets = np.zeros(self.num_cat_nodes + 1, dtype=np.int32)
        codes_list: list[int] = []
        tok_list: list[int] = []
        target_list: list[int] = []
        for u in range(self.num_cat_nodes):
            lvl = int(self.cat_depth[u])
            if lvl < 3:
                for c, ch in sorted(children_map[u].items()):
                    codes_list.append(c)
                    tok_list.append(lvl * CODEBOOK_SIZE + c)
                    target_list.append(ch)
            else:
                for c, iid in sorted(d3_leaves[u].items()):
                    codes_list.append(c)
                    tok_list.append(3 * CODEBOOK_SIZE + c)
                    target_list.append(-(iid + 1))
            child_offsets[u + 1] = len(codes_list)
        self.child_offsets = child_offsets
        self.child_codes = np.asarray(codes_list, dtype=np.int32)
        self.child_tok_ids = np.asarray(tok_list, dtype=np.int32)
        self.child_targets = np.asarray(target_list, dtype=np.int32)

        # Precompute admissible child mask [num_cat_nodes, 256] bool (level-local codes 0..255)
        adm_mask = np.zeros((self.num_cat_nodes, CODEBOOK_SIZE), dtype=np.bool_)
        for u in range(self.num_cat_nodes):
            s0, s1 = int(child_offsets[u]), int(child_offsets[u + 1])
            adm_mask[u, self.child_codes[s0:s1]] = True
        self.adm_mask_local = adm_mask

        # Precompute skeleton membership per node u:
        # u is in the catalog skeleton iff u == 0 OR (u has >= 2 children) OR (u has a branching descendant).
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

        # Precompute per-node subtree skeleton CSR (branching nodes in subtree of u)
        # Note: C side marks ancestors of every skeleton node automatically!
        skel_offsets = np.zeros(self.num_cat_nodes + 1, dtype=np.int32)
        skel_flat: list[int] = []
        # Gather branching descendants below u (including u if branching)
        sub_branch: list[list[int]] = [[] for _ in range(self.num_cat_nodes)]
        for u in range(self.num_cat_nodes - 1, -1, -1):
            lst = sub_branch[u]
            if self.cat_is_branching[u]:
                lst.append(u)
            if self.cat_depth[u] < 3:
                for ch in children_map[u].values():
                    if sub_branch[ch]:
                        lst.extend(sub_branch[ch])
        for u in range(self.num_cat_nodes):
            skel_flat.extend(sub_branch[u])
            skel_offsets[u + 1] = len(skel_flat)
        self.skel_offsets = skel_offsets
        self.skel_nodes = np.asarray(skel_flat, dtype=np.int32)

        # Build DFS order of the full catalog skeleton (used for 1-pass static mode & exact Model-K!)
        self.full_skel_dfs = self._build_static_dfs(self.catalog_skeleton_nodes)
        # Build DFS order of the full internal trie (all ~21K nodes) for exact reference sanity check
        self.full_trie_dfs = self._build_static_dfs(np.arange(self.num_cat_nodes, dtype=np.int32))

        # Initialize compiled C context
        self._lib = _load_lib()
        self._ctx = self._lib.sidecar_ctx_create(
            self.num_cat_nodes,
            self.num_items,
            self.cat_depth.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            self.cat_token_id.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            self.cat_parent.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            self.cat_is_branching.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            self.item_paths.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            self.skel_offsets.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            self.skel_nodes.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            int(len(self.skel_nodes)),
        )
        assert self._ctx, "failed to create SidecarTrieCtx"

    def __del__(self):
        if getattr(self, "_ctx", None):
            self._lib.sidecar_ctx_destroy(self._ctx)
            self._ctx = None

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

    def stats(self) -> dict[str, int]:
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

    def build_draft_batch_c(
        self,
        cand_items: np.ndarray,
        *,
        use_chain_prune: bool = True,
        bq: int = 16,
        max_groups: int | None = None,
        max_anc: int = 3,
        out_token_ids: np.ndarray | None = None,
        out_parents: np.ndarray | None = None,
        out_depths: np.ndarray | None = None,
        out_cat_nodes: np.ndarray | None = None,
        out_cu: np.ndarray | None = None,
        out_anc_table: np.ndarray | None = None,
    ) -> int:
        cand_items = np.ascontiguousarray(cand_items, dtype=np.int32)
        B, K = cand_items.shape
        cap = out_token_ids.shape[0]
        if max_groups is None:
            max_groups = out_anc_table.shape[1] if out_anc_table is not None else 1
        anc_ptr = (
            out_anc_table.ctypes.data_as(ctypes.POINTER(ctypes.c_int32))
            if out_anc_table is not None
            else ctypes.POINTER(ctypes.c_int32)()
        )
        total = self._lib.sidecar_build_draft_batch(
            self._ctx, B, K,
            cand_items.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            1 if use_chain_prune else 0,
            bq, max_groups, max_anc, cap,
            out_token_ids.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            out_parents.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            out_depths.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            out_cat_nodes.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            out_cu.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            anc_ptr,
        )
        if total < 0:
            raise RuntimeError(f"C sidecar_build_draft_batch overflow (cap={cap})")
        return int(total)

    def build_nodes_batch_c(
        self,
        node_offsets: np.ndarray,
        open_nodes: np.ndarray,
        *,
        use_skeleton: bool = True,
        bq: int = 16,
        max_groups: int | None = None,
        max_anc: int = 3,
        out_token_ids: np.ndarray | None = None,
        out_parents: np.ndarray | None = None,
        out_depths: np.ndarray | None = None,
        out_cat_nodes: np.ndarray | None = None,
        out_cu: np.ndarray | None = None,
        out_anc_table: np.ndarray | None = None,
    ) -> int:
        node_offsets = np.ascontiguousarray(node_offsets, dtype=np.int32)
        open_nodes = np.ascontiguousarray(open_nodes, dtype=np.int32)
        B = node_offsets.shape[0] - 1
        cap = out_token_ids.shape[0]
        if max_groups is None:
            max_groups = out_anc_table.shape[1] if out_anc_table is not None else 1
        anc_ptr = (
            out_anc_table.ctypes.data_as(ctypes.POINTER(ctypes.c_int32))
            if out_anc_table is not None
            else ctypes.POINTER(ctypes.c_int32)()
        )
        total = self._lib.sidecar_build_nodes_batch(
            self._ctx, B,
            node_offsets.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            open_nodes.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            1 if use_skeleton else 0,
            bq, max_groups, max_anc, cap,
            out_token_ids.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            out_parents.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            out_depths.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            out_cat_nodes.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            out_cu.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            anc_ptr,
        )
        if total < 0:
            raise RuntimeError(f"C sidecar_build_nodes_batch overflow (cap={cap})")
        return int(total)

    def certify_seq_c(
        self,
        lps_all: np.ndarray,
        parents: np.ndarray,
        depths: np.ndarray,
        cat_nodes: np.ndarray,
        *,
        k: int = 10,
        need_frontier: bool = True,
        return_scored: bool = False,
    ) -> tuple[list[tuple[int, float]], float, list[int], tuple[np.ndarray, np.ndarray] | None]:
        """Fast C Algorithm-1 + Section-3 chain-rule certification on precomputed [n, 256] float64 log-probs."""
        n = int(cat_nodes.shape[0])
        lps_c = np.ascontiguousarray(lps_all, dtype=np.float64)
        par_c = np.ascontiguousarray(parents, dtype=np.int32)
        dep_c = np.ascontiguousarray(depths, dtype=np.int32)
        cat_c = np.ascontiguousarray(cat_nodes, dtype=np.int32)

        max_front = self.num_cat_nodes
        max_open = self.num_cat_nodes
        max_scored = self.num_items + 64
        node_lp = np.empty(n, dtype=np.float64)
        fn = np.empty(max_front, dtype=np.int32)
        fs = np.empty(max_front, dtype=np.float64)
        top_i = np.empty(k, dtype=np.int32)
        top_s = np.empty(k, dtype=np.float64)
        n_top = ctypes.c_int32(0)
        op = np.empty(max_open, dtype=np.int32)
        n_op = ctypes.c_int32(0)
        sc_i = np.empty(max_scored, dtype=np.int32) if return_scored else None
        sc_s = np.empty(max_scored, dtype=np.float64) if return_scored else None
        n_sc = ctypes.c_int32(0)

        rc = self._lib.sidecar_certify_seq(
            self._ctx, n, k,
            lps_c.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            par_c.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            dep_c.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            cat_c.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            self.child_offsets.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            self.child_codes.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            self.child_targets.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            self.chain_item.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            1 if need_frontier else 0,
            node_lp.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            fn.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            fs.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            max_front,
            top_i.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            top_s.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            ctypes.byref(n_top),
            op.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            max_open,
            ctypes.byref(n_op),
            sc_i.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)) if return_scored else ctypes.POINTER(ctypes.c_int32)(),
            sc_s.ctypes.data_as(ctypes.POINTER(ctypes.c_double)) if return_scored else ctypes.POINTER(ctypes.c_double)(),
            max_scored if return_scored else 0,
            ctypes.byref(n_sc),
        )
        if rc != 0:
            raise RuntimeError(f"sidecar_certify_seq failed rc={rc}")
        nt = int(n_top.value)
        top10 = [(int(top_i[r]), float(top_s[r])) for r in range(nt)]
        sK = float(top_s[k - 1]) if nt >= k else -float("inf")
        open_nodes = op[: int(n_op.value)].tolist()
        scored_pair = (sc_i[: int(n_sc.value)], sc_s[: int(n_sc.value)]) if return_scored else None
        return top10, sK, open_nodes, scored_pair

    def certify_batch_omp_c(
        self,
        lps_all_f32: np.ndarray,
        cu: np.ndarray,
        parents_all: np.ndarray,
        depths_all: np.ndarray,
        cat_nodes_all: np.ndarray,
        *,
        k: int = 10,
        need_frontier: bool = True,
        return_scored: bool = False,
        out_buffers: dict[str, np.ndarray] | None = None,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[list[int]], list[tuple[np.ndarray, np.ndarray]] | None]:
        """OpenMP-parallel batched Algorithm-1 + Section-3 certification (FP32 input, FP64 accumulation)."""
        cu_c = np.ascontiguousarray(cu, dtype=np.int32)
        B = int(cu_c.shape[0]) - 1
        lps_c = np.ascontiguousarray(lps_all_f32, dtype=np.float32)
        par_c = np.ascontiguousarray(parents_all, dtype=np.int32)
        dep_c = np.ascontiguousarray(depths_all, dtype=np.int32)
        cat_c = np.ascontiguousarray(cat_nodes_all, dtype=np.int32)

        max_open = self.num_cat_nodes
        max_scored = (self.num_items + 64) if return_scored else 0
        if out_buffers is None:
            top_i = np.empty((B, k), dtype=np.int32)
            top_s = np.empty((B, k), dtype=np.float64)
            n_top = np.empty(B, dtype=np.int32)
            op = np.empty((B, max_open), dtype=np.int32)
            n_op = np.empty(B, dtype=np.int32)
            sc_i = np.empty((B, max_scored), dtype=np.int32) if return_scored else None
            sc_s = np.empty((B, max_scored), dtype=np.float64) if return_scored else None
            n_sc = np.empty(B, dtype=np.int32) if return_scored else None
        else:
            top_i = out_buffers["top_i"]
            top_s = out_buffers["top_s"]
            n_top = out_buffers["n_top"]
            op = out_buffers["op"]
            n_op = out_buffers["n_op"]
            sc_i = out_buffers.get("sc_i") if return_scored else None
            sc_s = out_buffers.get("sc_s") if return_scored else None
            n_sc = out_buffers.get("n_sc") if return_scored else None

        rc = self._lib.sidecar_certify_batch_omp(
            self._ctx,
            B,
            cu_c.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            k,
            lps_c.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            par_c.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            dep_c.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            cat_c.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            self.child_offsets.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            self.child_codes.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            self.child_targets.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            self.chain_item.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            1 if need_frontier else 0,
            max_open,
            max_scored,
            top_i.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            top_s.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            n_top.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            op.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            n_op.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            sc_i.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)) if (return_scored and sc_i is not None) else ctypes.POINTER(ctypes.c_int32)(),
            sc_s.ctypes.data_as(ctypes.POINTER(ctypes.c_double)) if (return_scored and sc_s is not None) else ctypes.POINTER(ctypes.c_double)(),
            n_sc.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)) if (return_scored and n_sc is not None) else ctypes.POINTER(ctypes.c_int32)(),
        )
        if rc != 0:
            raise RuntimeError(f"sidecar_certify_batch_omp failed rc={rc}")
        open_lists = [op[b, : int(n_op[b])].tolist() for b in range(B)]
        scored_list = (
            [(sc_i[b, : int(n_sc[b])], sc_s[b, : int(n_sc[b])]) for b in range(B)]
            if return_scored
            else None
        )
        return top_i, top_s, n_top, open_lists, scored_list

    def alloc_cert_omp_buffers(self, max_B: int, *, k: int = 10, with_scored: bool = True) -> dict[str, np.ndarray]:
        """Pre-allocate reusable output arenas for certify_batch_omp_c (zero malloc overhead)."""
        bufs = {
            "top_i": np.empty((max_B, k), dtype=np.int32),
            "top_s": np.empty((max_B, k), dtype=np.float64),
            "n_top": np.empty(max_B, dtype=np.int32),
            "op": np.empty((max_B, self.num_cat_nodes), dtype=np.int32),
            "n_op": np.empty(max_B, dtype=np.int32),
        }
        if with_scored:
            max_sc = self.num_items + 64
            bufs["sc_i"] = np.empty((max_B, max_sc), dtype=np.int32)
            bufs["sc_s"] = np.empty((max_B, max_sc), dtype=np.float64)
            bufs["n_sc"] = np.empty(max_B, dtype=np.int32)
        return bufs

    def build_gpu_tables(self, device) -> dict:
        """Build immutable GPU lookup tables for static skeleton cert & GPU-resident beam search."""
        import torch

        skel = self.full_skel_dfs
        skel_cat = skel["cat_nodes"]
        skel_par = skel["parents"]
        skel_dep = skel["depths"]
        n_skel = int(len(skel_cat))

        # Map catalog internal node -> skeleton DFS index (-1 if not in skeleton)
        cat_to_skel = np.full(self.num_cat_nodes, -1, dtype=np.int32)
        for idx, u in enumerate(skel_cat):
            cat_to_skel[int(u)] = idx

        # Depth-level edge tables for vectorized 3-step propagation (d=1, 2, 3)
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

        # For every catalog item m, find its deepest ancestor present in the skeleton
        # and the local code leading into the single-item chain (or depth-3 leaf).
        item_dfs = np.empty(self.num_items, dtype=np.int64)
        item_code = np.empty(self.num_items, dtype=np.int64)
        for m in range(self.num_items):
            # Walk [n3, n2, n1, 0] to find deepest skeleton node
            chosen_u = 0
            chosen_d = 0
            for d in (3, 2, 1, 0):
                u = int(self.item_paths[m, d])
                if cat_to_skel[u] >= 0:
                    chosen_u = u
                    chosen_d = d
                    break
            item_dfs[m] = int(cat_to_skel[chosen_u])
            item_code[m] = int(self.item_sids[m, chosen_d])

        # GPU-resident beam transition tables [num_cat_nodes, 256] int32
        child_table = np.full((self.num_cat_nodes, CODEBOOK_SIZE), -1, dtype=np.int32)
        leaf_table = np.full((self.num_cat_nodes, CODEBOOK_SIZE), -1, dtype=np.int32)
        for u in range(self.num_cat_nodes):
            if self.cat_depth[u] < 3:
                for c, ch in self.children_map[u].items():
                    child_table[u, c] = ch
            else:
                for c, iid in self.d3_leaves[u].items():
                    leaf_table[u, c] = iid

        # Gather indices for [N_skel, 256] vocab slice
        vocab_idx = skel_dep.astype(np.int64)[:, None] * CODEBOOK_SIZE + np.arange(CODEBOOK_SIZE, dtype=np.int64)[None, :]

        return {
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
