"""Reproducible synthetic & trace-derived tree generators (`src/journal_v2/synthetic_trees.py`).

Supports independent `topo_seed` and `tensor_seed`, node ordering (`dfs`, `bfs`, `random`),
within-batch heterogeneity, structural validity checks, and realized tree statistics.
"""
from __future__ import annotations

import math
from collections import deque
from typing import Any

import numpy as np


def _validate_and_stats(parents: np.ndarray, bq: int = 16) -> dict[str, Any]:
    """Validate rooted tree (parent[0]==0, no cycles) & compute realized tree stats."""
    N = int(len(parents))
    assert N >= 1 and int(parents[0]) == 0
    children: dict[int, list[int]] = {}
    for i in range(1, N):
        p = int(parents[i])
        assert 0 <= p < N and p != i, f"invalid parent edge {i} -> {p}"
        children.setdefault(p, []).append(i)
    depths = np.full(N, -1, dtype=np.int32)
    depths[0] = 0
    q = deque([0])
    visited = 1
    while q:
        u = q.popleft()
        for c in children.get(u, ()):
            assert depths[c] == -1, "cycle detected"
            depths[c] = depths[u] + 1
            q.append(c)
            visited += 1
    assert visited == N, f"disconnected tree: visited {visited} of {N}"

    # Visibility density & ancestor-union cardinality per BQ-node group
    vis_pairs = int(np.sum(depths + 1))
    vis_density = vis_pairs / max(1, N * N)
    n_groups = math.ceil(N / bq)
    u_cards = []
    for g in range(n_groups):
        s, e = g * bq, min((g + 1) * bq, N)
        union: set[int] = set()
        for u in range(s, e):
            cur = u
            while True:
                union.add(cur)
                if cur == 0:
                    break
                cur = int(parents[cur])
        u_cards.append(len(union))
    total_indep_anc = vis_pairs
    sum_u = sum(u_cards)
    anc_overlap = 1.0 - (sum_u / max(1, total_indep_anc))
    degs = [len(children.get(u, ())) for u in range(N)]
    internal_degs = [d for d in degs if d > 0]
    return {
        "N": N,
        "max_depth": int(depths.max()),
        "mean_depth": round(float(depths.mean()), 3),
        "branching_mean_internal": round(float(np.mean(internal_degs)), 3) if internal_degs else 0.0,
        "branching_max": int(max(degs)) if degs else 0,
        "vis_pairs": vis_pairs,
        "vis_density": round(vis_density, 4),
        "mean_union_card": round(float(np.mean(u_cards)), 2),
        "max_union_card": int(max(u_cards)),
        "ancestor_overlap": round(anc_overlap, 4),
        "depths": depths,
    }


def _reorder_tree(parents: np.ndarray, order: str, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    """Reorder tree nodes to `dfs` (preorder), `bfs` (level-order), or `random` (valid permutation keeping root=0)."""
    N = len(parents)
    ch: dict[int, list[int]] = {}
    for i in range(1, N):
        ch.setdefault(int(parents[i]), []).append(i)
    if order == "dfs":
        perm: list[int] = []
        st = [0]
        while st:
            u = st.pop()
            perm.append(u)
            for c in reversed(ch.get(u, ())):
                st.append(c)
    elif order == "bfs":
        perm = []
        q = deque([0])
        while q:
            u = q.popleft()
            perm.append(u)
            for c in ch.get(u, ()):
                q.append(c)
    elif order == "random":
        rest = np.arange(1, N)
        rng.shuffle(rest)
        perm = [0] + rest.tolist()
    else:
        raise ValueError(f"unknown order: {order}")
    inv = np.empty(N, dtype=np.int32)
    for new_i, old_i in enumerate(perm):
        inv[old_i] = new_i
    new_par = np.zeros(N, dtype=np.int32)
    for new_i, old_i in enumerate(perm):
        if new_i == 0:
            new_par[0] = 0
        else:
            new_par[new_i] = inv[int(parents[old_i])]
    st = _validate_and_stats(new_par)
    return new_par, st["depths"]


def generate_tree(
    family: str,
    N: int,
    *,
    topo_seed: int = 0,
    max_depth: int | None = None,
    branching: int = 4,
    skew_p: float = 0.75,
    order: str = "dfs",
    bq: int = 16,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """Generate a single rooted tree with exact structural checks & realized stats."""
    rng = np.random.default_rng(topo_seed)
    parents = np.zeros(N, dtype=np.int32)
    depths = np.zeros(N, dtype=np.int32)

    if N == 1:
        pass
    elif family == "chain":
        for i in range(1, N):
            parents[i] = i - 1
    elif family == "star":
        for i in range(1, N):
            parents[i] = 0
    elif family == "balanced":
        b = max(1, branching)
        for i in range(1, N):
            parents[i] = (i - 1) // b
            depths[i] = depths[parents[i]] + 1
            if max_depth is not None and depths[i] > max_depth:
                # Re-attach directly to an eligible parent with depth < max_depth
                elig = np.nonzero(depths[:i] < max_depth)[0]
                parents[i] = int(elig[i % len(elig)])
                depths[i] = depths[parents[i]] + 1
    elif family == "skewed":
        # Spine of length min(max_depth, N-1) plus skewed branching attachments
        md = max_depth if max_depth is not None else max(1, N // 4)
        md = min(md, N - 1)
        for i in range(1, md + 1):
            parents[i] = i - 1
            depths[i] = i
        for i in range(md + 1, N):
            if rng.random() < skew_p:
                cand = int(rng.integers(max(0, md - 3), md))
            else:
                elig = np.nonzero(depths[:i] < md)[0]
                cand = int(rng.choice(elig))
            parents[i] = cand
            depths[i] = depths[cand] + 1
    elif family == "random_recursive":
        md = max_depth if max_depth is not None else (N - 1)
        for i in range(1, N):
            elig = np.nonzero(depths[:i] < md)[0]
            p = int(rng.choice(elig))
            parents[i] = p
            depths[i] = depths[p] + 1
    elif family == "target_depth_tree":
        # Exact target max_depth with controlled branching for (depth x N) interaction sweeps
        md = max(1, min(max_depth if max_depth is not None else 4, N - 1))
        for i in range(1, md + 1):
            parents[i] = i - 1
            depths[i] = i
        # Attach remaining nodes preferentially to internal nodes of depth < md
        counts = np.zeros(N, dtype=np.int32)
        for i in range(1, md + 1):
            counts[parents[i]] += 1
        for i in range(md + 1, N):
            elig = np.nonzero((depths[:i] < md) & (counts[:i] < max(branching, 2)))[0]
            if len(elig) == 0:
                elig = np.nonzero(depths[:i] < md)[0]
            p = int(rng.choice(elig))
            parents[i] = p
            depths[i] = depths[p] + 1
            counts[p] += 1
    else:
        raise ValueError(f"unknown tree family: {family}")

    par_o, dep_o = _reorder_tree(parents, order, rng)
    stats = _validate_and_stats(par_o, bq=bq)
    stats.pop("depths")
    stats["family"] = family
    stats["order"] = order
    stats["topo_seed"] = topo_seed
    return par_o, dep_o, stats


def generate_batch_trees(
    family: str,
    B: int,
    N: int,
    *,
    topo_seed: int = 0,
    heterogeneous: bool = False,
    **kwargs: Any,
) -> tuple[np.ndarray, np.ndarray, list[dict[str, Any]]]:
    """Generate `[B, N]` parents/depths; when `heterogeneous=True`, mixes depths/families per slot."""
    p_np = np.zeros((B, N), dtype=np.int32)
    d_np = np.zeros((B, N), dtype=np.int32)
    stats = []
    if not heterogeneous:
        par, dep, st = generate_tree(family, N, topo_seed=topo_seed, **kwargs)
        p_np[:] = par
        d_np[:] = dep
        return p_np, d_np, [st]
    rng = np.random.default_rng(topo_seed)
    fams = ["balanced", "skewed", "random_recursive", "star"]
    for b in range(B):
        fb = fams[int(rng.integers(0, len(fams)))]
        kw = dict(kwargs)
        if fb in ("skewed", "random_recursive"):
            kw["max_depth"] = int(rng.integers(2, max(3, min(32, N))))
        elif fb == "balanced":
            kw["branching"] = int(rng.choice([2, 4, 8]))
        par, dep, st = generate_tree(fb, N, topo_seed=topo_seed * 1009 + b, **kw)
        p_np[b] = par
        d_np[b] = dep
        stats.append(st)
    return p_np, d_np, stats
