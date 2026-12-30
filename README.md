# QAttention: Exploiting Ancestor Sparsity for Efficient GPU Tree Attention

QAttention is a unified family of three GPU kernels and single-launch CUDA C++ metadata builders for **shared-prefix ancestor-sparse tree attention**, where each candidate node in a rooted tree attends densely to a shared context prefix and sparsely to only its own root-to-node ancestors.

## Implementations

All three kernels evaluate the same native-layout shared-prefix operator with FP32 online-softmax accumulation, fused or split prefix handling, and grouped-query attention (GQA) head packing:

1. **Grouped Walk (`grouped_walk`)**: Zero-metadata parent-pointer traversal supporting arbitrary node permutations and unbounded depth. Excels on shallow tries, non-DFS orderings, small launch-bound batches, and ultra-long prefixes.
2. **DFS Compact (`dfs_compact`)**: Sequential three-stage tensor-core tiling for depth-first preorder trees using lightweight strict-ancestor tables, removing the bounded union-size cap. Excels on deep or skewed DFS trees (including depths above 112) and wide-head regimes.
3. **Bounded Bitmap Compaction (`bounded_bitmap_compaction`)**: Gathers each query group's ancestor union (query group $B_q = 16$, capacity $C = 128$, 64-bit replicated visibility bitmaps) into uniform tensor-core tiles built in a single CUDA launch, with deterministic overflow fallback to DFS Compact (DFS) or Grouped Walk (non-DFS). Under DFS preorder, $|U_t| = \mathrm{depth}(s) + |G_t|$, guaranteeing zero overflow up to $d_{\max} \le 112$ independent of tree size $N$.

## Key Measured Findings

Evaluated without architecture-specific tuning across RTX 4000 Ada (`sm_89`), H100 80 GB (`sm_90`), and B200 (`sm_100`):

- **Certified generative retrieval (`B = 64`, IEEE FP32, 6 checkpoints across Amazon Beauty and Sports):** Grouped Walk accelerates online serving over disjoint validation-selected baselines by **1.19–1.23×** on Ada (vs. FlexAttention), **1.13–1.16×** on H100 (vs. FlexAttention/SDPA), and **1.12–1.17×** on B200 (vs. SDPA; pooled median ratios), while all three QAttention implementations maintain 100% FP64 top-10 set agreement across all 6,144 checkpoint–user pairs per GPU. Uncertified narrow beam search remains faster when certification is unnecessary.
- **Speculative decoding verification (SmolLM3-3B, BF16, 30 captured steps):** Eager verification accelerates over CUDA-masked SDPA by **1.14×** on Ada (Bitmap Compaction; **1.12×** closed-loop throughput across 60 prompts), **1.31×** on H100 (Grouped Walk), and **1.41×** on B200 (Grouped Walk).
- **Standalone CUDA Graph launch isolation (`P = 64`, 6 preselected traces × 5 sessions):** Capturing GPU metadata construction plus 36 standalone attention layers eliminates the eager standalone launch plateau across all three GPUs, flipping Bitmap Compaction to **2.38×** (Ada), **2.11×** (H100), and **1.98×** (B200) over Grouped Walk. Full-model CUDA Graph verification was not directly measured.
- **Regimes where external baselines lead:** Dense CUDA-masked SDPA leads tiny FP32 trees (`N <= 128, D <= 32`) and H100 unit-GQA (`r = 1, D = 128`, reversing on B200 under PyTorch 2.8); GPU-prepared Paddle FlashMask FA2 leads large heterogeneous `B = 4, N = 192` DFS batches on Ada; and Spancast leads degenerate 256-node chains (`d = 255`).

## Installation

```bash
pip install -e .
```

See [INSTALL.md](INSTALL.md) for the tested CUDA 12.8 / PyTorch 2.8.0+cu128 / Triton 3.4.0 environment and instructions for obtaining non-redistributable datasets, pretrained weights, and upstream baseline repositories.

## Minimal Usage Example

Requires an NVIDIA GPU with CUDA 12.x, PyTorch 2.8+, and Triton 3.4+:

```bash
python3 examples/minimal_usage.py
```

```python
import torch
from qattention import (
    grouped_walk,
    dfs_compact,
    bounded_bitmap_compaction,
    build_dfs_ancestor_table_cuda,
    build_dfs_bitmap_meta_cuda,
)

# Shared prefix (B=1, H_kv=4, P=64, D=128) and DFS candidate tree (N=32, H_q=16)
# See examples/minimal_usage.py for full tensor construction and FP64 verification.
```

## Reproducibility Workflows

We distinguish four distinct workflows:

1. **CPU-only reproduction of published measurements (no GPU required):**
   Verifies SHA-256 checksums of all 239 archived evidence files in `data/`, recomputes Tier-1 raw JSONL statistics (specialized shared-prefix medians/CIs, small-tree prefix × context analysis, and Ada/H100/B200 cross-architecture analyses), regenerates `derived_tables/*.csv` and all 11 vector PDF figures (`figures/*.pdf`), and runs CPU unit tests:
   ```bash
   CUDA_VISIBLE_DEVICES="" PYTHONDONTWRITEBYTECODE=1 python3 scripts/reproduce_cpu.py
   ```
2. **Executing QAttention kernels and unit tests on an NVIDIA GPU:**
   ```bash
   python3 examples/minimal_usage.py
   pytest tests/test_kernels_correctness.py
   ```
3. **Reproducing original GPU benchmark campaigns:**
   GPU reference harnesses are in `scripts/benchmarks/` (with all required `src/` modules included). Executing them requires an NVIDIA GPU plus the external pretrained weights and upstream baselines listed in [INSTALL.md](INSTALL.md).
4. **Training or obtaining application checkpoints:**
   Pretrained LLM weights (`HuggingFaceTB/SmolLM3-3B`, Spancast drafter, `Gemma 4 E2B`), Amazon Reviews 2014 datasets, and trained SIDECAR checkpoints are not redistributed due to upstream licensing and size; see [INSTALL.md](INSTALL.md) and [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).

## Repository Layout

- `qattention/` — Installable QAttention Python package (Triton kernels and single-launch CUDA C++ metadata builders).
- `src/` — Release-safe modules supporting the GPU reference benchmark harnesses.
- `examples/` — Minimal working GPU usage example (`minimal_usage.py`).
- `tests/` — CPU reproduction/identity tests (`test_cpu_reproduction.py`) and GPU FP64/overflow correctness tests (`test_kernels_correctness.py`).
- `scripts/` — CPU-only reproduction pipeline (`reproduce_cpu.py`, raw JSONL analyzers, table/figure generators) and GPU benchmark harnesses (`scripts/benchmarks/`).
- `data/` — Archived experimental evidence underlying the paper (operational cloud receipts excluded; personal paths sanitized in 10 session-metadata files with zero changes to experimental measurements; checksums in `PUBLIC_DATA_MANIFEST.json`).
- `derived_tables/` — Machine-readable CSV tables regenerated from `data/`.
- `CLAIM_TO_ARTIFACT_MAP.md` — Mapping between manuscript figures/tables and `data/` + `scripts/`.

## Legacy Release

Commit 1 on `main` preserves the complete earlier MLSys/NeurIPS-era snapshot of this repository for historical reference. The current release (Commit 2) supersedes it with the unified three-kernel QAttention family, single-launch CUDA metadata builders, and cross-architecture Ada/H100/B200 evaluation.
