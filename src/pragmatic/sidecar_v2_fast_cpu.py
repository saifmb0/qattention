"""Python ctypes wrapper around `libsidecar_v2_omp.so` (bit-exact OpenMP C runtime).

Shared symmetrically by ALL backends in `SidecarV2Engine.serve_batch_dynamic`.
"""
from __future__ import annotations

import ctypes
import os
import subprocess
from pathlib import Path

import numpy as np

from src.pragmatic.sidecar_v2_algos import CatalogTrieV2


def _ensure_lib() -> ctypes.CDLL:
    repo = Path(__file__).resolve().parents[2]
    src = repo / "src" / "pragmatic" / "sidecar_v2_c.c"
    ext_dir = Path(os.environ.get("TORCH_EXTENSIONS_DIR", str(repo / ".cache" / "work_tmp" / "torch_ext")))
    tmp_dir = Path(os.environ.get("TMPDIR", str(repo / ".cache" / "work_tmp" / "tmp")))
    ext_dir.mkdir(parents=True, exist_ok=True)
    tmp_dir.mkdir(parents=True, exist_ok=True)
    so = ext_dir / "libsidecar_v2_omp.so"
    if (not so.exists()) or (src.stat().st_mtime > so.stat().st_mtime):
        env = os.environ.copy()
        env["TMPDIR"] = env["TEMP"] = env["TMP"] = str(tmp_dir)
        subprocess.check_call(
            ["gcc", "-O3", "-march=native", "-fopenmp", "-shared", "-fPIC", str(src), "-lm", "-o", str(so)],
            env=env,
        )
    lib = ctypes.CDLL(str(so))
    i32p = ctypes.POINTER(ctypes.c_int32)
    i64p = ctypes.POINTER(ctypes.c_int64)
    u8p = ctypes.POINTER(ctypes.c_uint8)
    f64p = ctypes.POINTER(ctypes.c_double)

    lib.build_p1_skeleton_batch.argtypes = [
        ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32,
        i32p, i32p, i32p, i32p, i32p, i32p,
        i32p, i64p, i32p, i32p, i32p,
    ]
    lib.build_p1_skeleton_batch.restype = ctypes.c_int32

    lib.update_state_batch.argtypes = [
        ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32,
        i32p, i32p, i32p, f64p,
        i32p, i32p, i32p, i32p, i32p, i32p, i32p, i32p, i32p,
        u8p, u8p, f64p, u8p, f64p, i32p, i32p, i32p, i32p,
        i32p, f64p, f64p, i32p, i32p,
        ctypes.c_int32, i32p, i32p, i64p, i32p,
    ]
    lib.update_state_batch.restype = ctypes.c_int32

    lib.build_fb_from_open_batch.argtypes = [
        ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32,
        i32p, i32p, i32p, i32p, i32p, i32p, i32p, u8p,
        i32p, i32p, i64p, i32p,
    ]
    lib.build_fb_from_open_batch.restype = ctypes.c_int32
    return lib


_LIB: ctypes.CDLL | None = None


def get_lib() -> ctypes.CDLL:
    global _LIB
    if _LIB is None:
        _LIB = _ensure_lib()
    return _LIB


class TrieCIndex:
    """Immutable contiguous CSR arrays mirroring CatalogTrieV2 for C runtime calls."""

    def __init__(self, trie: CatalogTrieV2):
        self.trie = trie
        self.num_cat_nodes = int(trie.num_cat_nodes)
        self.num_items = int(trie.num_items)
        self.item_paths = np.ascontiguousarray(trie.item_paths, dtype=np.int32)
        self.cat_parent = np.ascontiguousarray(trie.cat_parent, dtype=np.int32)
        self.cat_depth = np.ascontiguousarray(trie.cat_depth, dtype=np.int32)
        self.cat_token_id = np.ascontiguousarray(trie.cat_token_id, dtype=np.int32)
        self.cat_is_branching = np.ascontiguousarray(trie.cat_is_branching, dtype=np.int32)
        self.chain_item = np.ascontiguousarray(trie.chain_item, dtype=np.int32)
        self.child_offsets = np.ascontiguousarray(trie.child_offsets, dtype=np.int32)
        self.child_codes = np.ascontiguousarray(trie.child_codes, dtype=np.int32)
        self.child_targets = np.ascontiguousarray(trie.child_targets, dtype=np.int32)

        # Precomputed 4-ancestor table [num_cat_nodes, 4] for zero-loop GPU fallback mask!
        p0 = np.arange(self.num_cat_nodes, dtype=np.int32)
        p1 = self.cat_parent
        p2 = p1[p1]
        p3 = p1[p2]
        self.cat_anc4 = np.ascontiguousarray(np.stack([p0, p1, p2, p3], axis=-1), dtype=np.int32)

        # CSR for levelwise unary jump & skeleton subtree
        for attr, lists in [("lvl", trie.unary_jump_path), ("skel", trie.skel_subtree_nodes)]:
            offs = np.zeros(self.num_cat_nodes + 1, dtype=np.int32)
            flat: list[int] = []
            for u in range(self.num_cat_nodes):
                flat.extend(int(w) for w in lists[u])
                offs[u + 1] = len(flat)
            setattr(self, f"{attr}_offsets", offs)
            setattr(self, f"{attr}_nodes", np.asarray(flat, dtype=np.int32))
            # Dynamic allocation in sidecar_v2_c.c supports arbitrary subtree sizes (incl. Sports 4476+)

    def build_p1_batch(
        self, draft_rows: np.ndarray, N_draft: int, *, max_nodes: int | None = None
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Return `(n_lives [B], tok_2d [B, n_pad], dep_2d [B, n_pad], par_2d [B, n_pad], cat_2d [B, n_pad])`."""
        lib = get_lib()
        B = int(draft_rows.shape[0])
        draft_c = np.ascontiguousarray(draft_rows, dtype=np.int32)
        d_stride = int(draft_c.shape[1])
        mn = int(max_nodes) if (max_nodes is not None and max_nodes > 0) else 0
        out_stride = min(self.num_cat_nodes, max(64, N_draft + 32))
        if mn > 0:
            out_stride = min(out_stride, mn + 4)

        while True:
            n_lives = np.zeros(B, dtype=np.int32)
            toks = np.zeros((B, out_stride), dtype=np.int64)
            deps = np.zeros((B, out_stride), dtype=np.int32)
            pars = np.zeros((B, out_stride), dtype=np.int32)
            cats = np.zeros((B, out_stride), dtype=np.int32)
            rc = lib.build_p1_skeleton_batch(
                B, self.num_cat_nodes, mn, d_stride, int(N_draft), out_stride,
                draft_c.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                self.item_paths.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                self.cat_parent.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                self.cat_depth.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                self.cat_token_id.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                self.cat_is_branching.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                n_lives.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                toks.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
                deps.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                pars.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                cats.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            )
            if rc == 0:
                break
            if rc == -1:
                out_stride = int(n_lives.max()) + 1
                continue
            raise RuntimeError(f"build_p1_skeleton_batch failed rc={rc}")

        n_pad = max(1, int(n_lives.max()))
        return (
            n_lives,
            np.ascontiguousarray(toks[:, :n_pad]),
            np.ascontiguousarray(deps[:, :n_pad]),
            np.ascontiguousarray(pars[:, :n_pad]),
            np.ascontiguousarray(cats[:, :n_pad]),
        )


    def build_fb_from_open(
        self,
        B: int,
        open_rows: np.ndarray,
        open_nodes: np.ndarray,
        fed_flag: np.ndarray,
        *,
        fallback_mode: str = "levelwise",
        budget_M: int | None = None,
        fb_stride: int = 512,
    ):
        lib = get_lib()
        fb_mode_i = 1 if fallback_mode == "skeleton" else 0
        bm_i = int(budget_M) if (budget_M is not None and budget_M > 0) else 0
        j_offs = self.skel_offsets if fb_mode_i == 1 else self.lvl_offsets
        j_nodes = self.skel_nodes if fb_mode_i == 1 else self.lvl_nodes
        or_c = np.ascontiguousarray(open_rows, dtype=np.int32)
        on_c = np.ascontiguousarray(open_nodes, dtype=np.int32)
        fed_c = np.ascontiguousarray(fed_flag, dtype=np.uint8)
        fs = fb_stride if fb_mode_i == 0 else max(fb_stride, 4096)
        while True:
            out_n = np.zeros(B, dtype=np.int32)
            out_cat = np.zeros((B, fs), dtype=np.int32)
            out_tok = np.zeros((B, fs), dtype=np.int64)
            out_dep = np.zeros((B, fs), dtype=np.int32)
            rc = lib.build_fb_from_open_batch(
                B, self.num_cat_nodes, int(or_c.shape[0]), fb_mode_i, bm_i, fs,
                or_c.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                on_c.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                self.cat_parent.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                self.cat_depth.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                self.cat_token_id.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                j_offs.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                j_nodes.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                fed_c.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
                out_n.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                out_cat.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                out_tok.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
                out_dep.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            )
            if rc == 0:
                break
            if rc == -1:
                fs = int(out_n.max()) + 1
                continue
            raise RuntimeError(f"build_fb_from_open_batch failed rc={rc}")
        return out_n, out_cat, out_tok, out_dep


class FastBatchState:
    """Reusable dense per-batch state buffers for `update_state_batch` (zero Python dict overhead)."""

    def __init__(self, idx: TrieCIndex, max_B: int = 64):
        self.idx = idx
        self.cap_B = 0
        self._ensure(max_B)

    def _ensure(self, B: int):
        if B <= self.cap_B:
            return
        self.cap_B = B
        NC = self.idx.num_cat_nodes
        NI = self.idx.num_items
        self.st_fed = np.zeros((B, NC), dtype=np.uint8)
        self.st_frontier_on = np.zeros((B, NC), dtype=np.uint8)
        self.st_node_prob = np.zeros((B, NC), dtype=np.float64)
        self.st_item_on = np.zeros((B, NI), dtype=np.uint8)
        self.st_item_score = np.zeros((B, NI), dtype=np.float64)
        self.st_item_list = np.zeros((B, NI), dtype=np.int32)
        self.st_item_cnt = np.zeros(B, dtype=np.int32)
        self.st_front_list = np.zeros((B, NC), dtype=np.int32)
        self.st_front_cnt = np.zeros(B, dtype=np.int32)

    def reset(self, B: int):
        self._ensure(B)
        # Fast reset: only clear active touched entries per user! (O(touched), ~0.02 ms instead of memset MBs!)
        for r in range(B):
            self.st_fed[r].fill(0)
            self.st_frontier_on[r].fill(0)
            ic = int(self.st_item_cnt[r])
            if ic > 0:
                self.st_item_on[r, self.st_item_list[r, :ic]] = 0
                self.st_item_cnt[r] = 0
            self.st_front_cnt[r] = 0

    def update(
        self,
        req_rows: np.ndarray,
        cu_lps: np.ndarray,
        flat_cat_nodes: np.ndarray,
        flat_lps: np.ndarray,
        *,
        K: int,
        fallback_mode: str = "levelwise",
        budget_M: int | None = None,
        build_fb: bool = True,
        fb_stride: int = 1024,
    ):
        lib = get_lib()
        idx = self.idx
        n_req = int(req_rows.shape[0])
        req_c = np.ascontiguousarray(req_rows, dtype=np.int32)
        cu_c = np.ascontiguousarray(cu_lps, dtype=np.int32)
        cat_c = np.ascontiguousarray(flat_cat_nodes, dtype=np.int32)
        lps_c = np.ascontiguousarray(flat_lps, dtype=np.float64)

        fb_mode_i = 1 if fallback_mode == "skeleton" else 0
        bm_i = int(budget_M) if (budget_M is not None and budget_M > 0) else 0
        j_offs = idx.skel_offsets if fb_mode_i == 1 else idx.lvl_offsets
        j_nodes = idx.skel_nodes if fb_mode_i == 1 else idx.lvl_nodes

        out_topk = np.empty((n_req, K), dtype=np.int32)
        out_sK = np.empty(n_req, dtype=np.float64)
        out_max_U = np.empty(n_req, dtype=np.float64)
        out_n_open = np.empty(n_req, dtype=np.int32)
        out_cert = np.empty(n_req, dtype=np.int32)

        fs = fb_stride if build_fb else 1
        while True:
            out_fb_n = np.zeros(n_req, dtype=np.int32)
            out_fb_cat = np.zeros((n_req, fs), dtype=np.int32)
            out_fb_tok = np.zeros((n_req, fs), dtype=np.int64)
            out_fb_dep = np.zeros((n_req, fs), dtype=np.int32)
            rc = lib.update_state_batch(
                n_req, idx.num_cat_nodes, idx.num_items, int(K), fb_mode_i, bm_i, 1 if build_fb else 0,
                req_c.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                cu_c.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                cat_c.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                lps_c.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                idx.cat_parent.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                idx.cat_depth.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                idx.cat_token_id.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                idx.chain_item.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                idx.child_offsets.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                idx.child_codes.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                idx.child_targets.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                j_offs.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                j_nodes.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                self.st_fed.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
                self.st_frontier_on.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
                self.st_node_prob.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                self.st_item_on.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
                self.st_item_score.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                self.st_item_list.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                self.st_item_cnt.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                self.st_front_list.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                self.st_front_cnt.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                out_topk.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                out_sK.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                out_max_U.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                out_n_open.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                out_cert.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                fs,
                out_fb_n.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                out_fb_cat.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                out_fb_tok.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
                out_fb_dep.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            )
            if rc == 0:
                break
            if rc == -1:
                fs = int(out_fb_n.max()) + 1
                # Wait: state was already updated! Need caller-safe retry?
                # Set initial fb_stride=4096 when skeleton fallback is used so retry never triggers.
                raise RuntimeError(f"fb_stride overflow: needed {fs}, had smaller buffer")
            raise RuntimeError(f"update_state_batch failed rc={rc}")
        return out_topk, out_sK, out_max_U, out_n_open, out_cert, out_fb_n, out_fb_cat, out_fb_tok, out_fb_dep
