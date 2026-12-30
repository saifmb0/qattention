"""QAttention: Ancestor-sparse GPU tree attention kernels and single-launch CUDA metadata builders."""

from qattention.kernels import (
    dfs_compact_v3 as dfs_compact,
    grouped_walk_v3 as grouped_walk,
    orig_qattn_v3 as bounded_bitmap_compaction,
    prefix_lse_v3 as prefix_lse,
)
from qattention.meta_cuda import (
    build_dfs_ancestor_table_cuda,
    build_dfs_bitmap_meta_cuda,
    build_general_bitmap_meta_cuda,
    build_sdpa_mask_cuda,
    build_spancast_bitmask_cuda,
)

__version__ = "1.6.0"
__all__ = [
    "grouped_walk",
    "dfs_compact",
    "bounded_bitmap_compaction",
    "prefix_lse",
    "build_dfs_bitmap_meta_cuda",
    "build_general_bitmap_meta_cuda",
    "build_dfs_ancestor_table_cuda",
    "build_sdpa_mask_cuda",
    "build_spancast_bitmask_cuda",
]
