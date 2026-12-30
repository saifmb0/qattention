"""Minimal working GPU usage example for all three QAttention implementations.

Demonstrates Grouped Walk, DFS Compact, and Bounded Bitmap Compaction on a
depth-first candidate tree attached to a shared context prefix, verified against
an exact FP64 dense masked attention reference.

Requires an NVIDIA GPU with CUDA 12.x, PyTorch 2.8+, and Triton 3.4+.
"""
from __future__ import annotations

import math
import torch

from qattention import (
    bounded_bitmap_compaction,
    build_dfs_ancestor_table_cuda,
    build_dfs_bitmap_meta_cuda,
    dfs_compact,
    grouped_walk,
)


def dense_fp64_reference(
    q: torch.Tensor,
    k_tree: torch.Tensor,
    v_tree: torch.Tensor,
    k_pref: torch.Tensor,
    v_pref: torch.Tensor,
    parents: torch.Tensor,
) -> torch.Tensor:
    """Exact FP64 shared-prefix ancestor-sparse attention reference."""
    B, N, H_q, D = q.shape
    H_kv = k_tree.shape[2]
    P = k_pref.shape[2]
    r = H_q // H_kv
    scale = 1.0 / math.sqrt(D)

    out = torch.empty((B, N, H_q, D), dtype=torch.float64, device=q.device)
    p_cpu = parents.cpu().tolist()
    for b in range(B):
        mask = torch.zeros((N, P + N), dtype=torch.bool, device=q.device)
        mask[:, :P] = True
        for i in range(N):
            cur = i
            while True:
                mask[i, P + cur] = True
                nxt = p_cpu[b][cur]
                if nxt == cur:
                    break
                cur = nxt
        for h in range(H_q):
            kv_h = h // r
            qb = q[b, :, h, :].double()
            kb = torch.cat([k_pref[b, kv_h].double(), k_tree[b, :, kv_h, :].double()], dim=0)
            vb = torch.cat([v_pref[b, kv_h].double(), v_tree[b, :, kv_h, :].double()], dim=0)
            logits = (qb @ kb.T) * scale
            logits = logits.masked_fill(~mask, float("-inf"))
            probs = torch.softmax(logits, dim=-1)
            out[b, :, h, :] = probs @ vb
    return out


def main() -> None:
    if not torch.cuda.is_available():
        raise SystemExit("CUDA GPU required to execute QAttention kernels.")

    device = torch.device("cuda")
    dtype = torch.bfloat16
    B, N, P, H_q, H_kv, D = 1, 12, 64, 16, 4, 128

    # 12-node DFS candidate tree from Figure 1 of the QAttention paper
    parents = torch.tensor([[0, 0, 1, 1, 1, 4, 4, 1, 0, 8, 8, 8]], dtype=torch.int32, device=device)
    depths = torch.tensor([[0, 1, 2, 2, 2, 3, 3, 2, 1, 2, 2, 2]], dtype=torch.int32, device=device)

    torch.manual_seed(0)
    q = torch.randn((B, N, H_q, D), dtype=dtype, device=device)
    k_tree = torch.randn((B, N, H_kv, D), dtype=dtype, device=device)
    v_tree = torch.randn((B, N, H_kv, D), dtype=dtype, device=device)
    k_pref = torch.randn((B, H_kv, P, D), dtype=dtype, device=device)
    v_pref = torch.randn((B, H_kv, P, D), dtype=dtype, device=device)

    ref = dense_fp64_reference(q, k_tree, v_tree, k_pref, v_pref, parents)

    # 1. Grouped Walk (zero metadata)
    out_gw = grouped_walk(q, k_tree, v_tree, parents, k_pref=k_pref, v_pref=v_pref, max_depth=128)

    # 2. DFS Compact (lightweight strict-ancestor table)
    anc_table, anc_len = build_dfs_ancestor_table_cuda(parents, depths)
    out_dfs = dfs_compact(
        q, k_tree, v_tree, depths, anc_table, anc_len, k_pref=k_pref, v_pref=v_pref, max_depth=128
    )

    # 3. Bounded Bitmap Compaction (single-launch CUDA DFS warp-ballot builder)
    key_idx, vis_bitmap, union_len, _overflow = build_dfs_bitmap_meta_cuda(parents, depths, g_heads=4)
    out_bit = bounded_bitmap_compaction(
        q, k_tree, v_tree, key_idx, vis_bitmap, union_len, k_pref=k_pref, v_pref=v_pref
    )

    for name, out in [("Grouped Walk", out_gw), ("DFS Compact", out_dfs), ("Bitmap Compaction", out_bit)]:
        max_err = (out.double() - ref).abs().max().item()
        print(f"{name:18s} max abs error vs FP64: {max_err:.6f}")


if __name__ == "__main__":
    main()
