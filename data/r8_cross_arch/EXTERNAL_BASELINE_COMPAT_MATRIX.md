# R8 External Baseline Compatibility and Numerical Correctness Matrix

Evaluated on `B ∈ {1, 4}`, `N ∈ {32, 96, 192}` (heterogeneous trees at `B=4`), `P = 512`, `BF16`, `D = 128`, `Hq = 16`, `Hkv = 4` (`r = 4`), 36 distinct model-derived `SmolLM3-3B` layers (Part C1) and 30 naturally captured `SmolLM3-3B` verification steps (`P_natural = 31–159`, Part C2).

**BF16 FP64 Correctness Thresholds:** `max_abs ≤ 0.05`, `rel_l2 ≤ 0.015`, plus bit-exact (`0.0`) GPU-vs-CPU FlashMask index parity.

| Implementation | Repository / Version | Dispatched Kernel / Path | RTX 4000 Ada (`sm_89`) | H100 80 GB (`sm_90`) | B200 (`sm_100`) |
|---|---|---|---|---|---|
| **Grouped Walk v3** | `src/journal_v2/kernels_v3.py` (frozen) | Triton 3.4.0 `_grouped_walk_v3_kernel` (`GH=4`, fused) | PASS (`R4/R7`, `max_abs ≤ 0.0037`) | PASS (`max_abs = 0.00208`) | PASS (`max_abs = 0.00208`) |
| **DFS Compact v3** | `src/journal_v2/kernels_v3.py` (frozen) | Triton 3.4.0 `_dfs_compact_v3_kernel` + `launch_anc_table_dfs` | PASS (`R4/R7`, `max_abs ≤ 0.0037`) | PASS (`max_abs = 0.00220`) | PASS (`max_abs = 0.00220`) |
| **Bitmap Compaction v3** | `src/journal_v2/kernels_v3.py` (frozen) | Triton 3.4.0 `_orig_qattn_v3_kernel` + `launch_orig_qattn_meta_dfs` | PASS (`R4/R7`, `max_abs ≤ 0.0037`) | PASS (`max_abs = 0.00238`) | PASS (`max_abs = 0.00238`) |
| **PyTorch SDPA** | `torch==2.8.0+cu128` | `F.scaled_dot_product_attention(..., enable_gqa=True)` + `launch_sdpa_mask` | PASS (`max_abs = 0.00190`) | PASS (`max_abs = 0.00195`) | PASS (`max_abs = 0.00195`) |
| **Spancast** | `.cache/upstream/Spancast` + `launch_spancast_bitmask` | Triton `spancast_dense_tree_part` (split prefix via `prefix_lse_v3`) | PASS (`max_abs ≤ 0.004`) | PASS (`max_abs = 0.00379`) | PASS (`max_abs = 0.00379`) |
| **FlashMask-4 Native (GPU & CPU prep)** | `THVFLM/FlashMask@5b1d0dcafd2d12e1b7df665223530fcbe140c270` (`nvidia-cutlass-dsl==4.5.2`) | Native PyTorch CuTe DSL (`flashmask.frontend.torch`, `pack_gqa=False`, 2ch `(LTS,UTE)`, `launch_flashmask_2ch_dfs`) | Unsupported (`sm_89`: `_check_cutedsl_supported` requires `SM90/SM100`; R4 used Paddle 3.3.1 FA2 on Ada) | PASS (`FlashAttentionForwardSm90`; `max_abs = 0.00238`; GPU-vs-CPU idx = `0.0`) | PASS (`FlashAttentionForwardSm100`; `max_abs = 0.00238`; GPU-vs-CPU idx = `0.0`) |
| **FastTree (Split)** | `PanZaifeng/FastTree-Artifact@167928b5` | Triton `_fasttree_decode_stage1` + LSE stage-2 + `_fused_lse_merge_kernel` | PASS (`R4`) | Skipped (packaging omission: missing `mlsys_fasttree_compiled_control_v2.py` in H100 image; fixed before B200) | PASS (`max_abs = 0.00379`) |
| **BinFlash (Split GQA)** | `BinFlash@24783174` | Triton `_binflash_gqa_natural` + `_fused_lse_merge_kernel` | PASS (`R4`; note FP16 natural-LSE exceeded 0.003 on 4/36 R4 snapshots) | PASS (`max_abs = 0.00379`, BF16) | PASS (`max_abs = 0.00379`, BF16) |
| **FlexAttention** | `torch==2.8.0+cu128` (`torch.compile`) | Inductor/Triton `flex_attention` (tested in Exp D FP32 `D=32` and Exp E BF16 `D=128/512`) | PASS `D=32, 128`; **FAIL** `D=512` (`InductorError` SMEM) | PASS `D=32, 128` (5/80 recompile spikes on `beauty_seed1`); **FAIL** `D=512` (`InductorError`) | PASS `D=32, 128`; **FAIL** `D=512` (`InductorError`) |
