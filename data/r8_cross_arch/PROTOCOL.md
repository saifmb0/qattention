# R8 Cross-Architecture Validation Protocol (`qattention_r8_cross_arch_validation_v1`)

**Status:** Frozen prior to datacenter GPU execution (`2026-12-25`).  
**Machine-readable protocol:** `experiments/r8_cross_arch/PROTOCOL.json`.  
**Frozen H100 manifest:** `experiments/r8_cross_arch/MANIFEST_H100.json`.

## 1. Objective and Scope

This protocol tests whether QAttention's empirical behavior generalizes across three GPU architectures without architecture-specific kernel tuning:

1. **NVIDIA RTX 4000 Ada Generation (`sm_89`, 20 GB)** — local workstation (existing R7 Exp A + R4 Exp C + R5/R6 Exp D + new R8 Exp B).
2. **NVIDIA H100 80 GB (`sm_90`, Hopper)** — single bounded Modal allocation (1 of 2), executing Exps A–E.
3. **NVIDIA B200 (`sm_100`, Blackwell)** — single bounded Modal allocation (2 of 2), launched only after H100 terminates and passes the mandatory 9-point pre-launch gate.

All QAttention v3 Triton kernels (`src/journal_v2/kernels_v3.py`) and CUDA C++ metadata builders (`src/journal_v2/meta_cuda.cu`) remain strictly frozen. They are recompiled for `sm_90` and `sm_100` without tuning tile sizes, warp counts, or heuristics.

## 2. Resource Discipline and Durability Controls

- **Existing infrastructure:** Reuses Modal app `qattention-journal-v2-h100`, volume `qattention-pivot-model-cache`, and volume `qattention-h100-evidence`.
- **Sequential single-GPU execution:** `min_containers=0`, `max_containers=1`, `buffer_containers=0`, `scaledown_window=2`, `retries=0`, `single_use_containers=True`.
- **Zero downloads/installs on GPUs:** All 740 non-LLM assets (6 SIDECAR checkpoints, staged user sequences, compact FP64 top-10 references, 30 captured SmolLM3-3B steps, 180 independent trees, upstream FlashMask-4/Spancast/FastTree/BinFlash sources) and all 9 pinned `HuggingFaceTB/SmolLM3-3B` files (rev `fcdab600285a1a9288ed2b08a38e2499bb9cca79`) were staged and SHA-256 verified on CPU before any GPU allocation.
- **Rescheduling guard & watchdog:** Every completed session and block persists `campaign_state.json` via `evidence_vol.commit()`, preventing a rescheduled container from repeating completed blocks. A client-side watchdog persists the `FunctionCall` ID and issues `fc.cancel(terminate_containers=True)` upon exceeding the deadline or abnormal termination.
- **Budget priority:** Primary blocks (A, B, C) execute first; if remaining budget falls below a secondary block's minimum threshold before it begins, that secondary block (D or E) is cleanly skipped without truncating any primary block's 5-session protocol.

## 3. Experimental Blocks

| Block | Priority | Workload | Sessions | Correctness Gate |
|---|---|---|---:|---|
| **A** | Highest | Pretrained SmolLM3-3B (`BF16, L=36, Hq=16, Hkv=4, D=128, Gh=4`), `B=1`, 30 held-out real trees (`N=77–96`), counterfactual `P ∈ {32,64,128,256,512,1024}`, `standalone_36l` vs. `interleaved_model`, `GW/DFS/Bitmap v3` | 5 | Session 0: 108 FP64 dense checks (`max_abs ≤ 0.025`), bit-exact (`0.0`) layer-0 parity, argmax vs. SDPA |
| **B** | High | CUDA Graph launch-overhead isolation on 6 preselected R7 traces (`idx ∈ {0,7,16,19,20,27}`, 2 code / 2 nlg / 2 math, `N=92–96`), `P ∈ {64,512,1024}`, eager vs. CUDA Graph (prepared & prep-inclusive) | 5 | Session 0: capture prep+36L graph on trace 0 (`N=96`), mutate all 36 layers Q/K/V and tree topology in-place to trace 16 (`N=96`, depth 22 vs 14), assert `0.0` vs. fresh eager and `≤ 0.025` vs. FP64 |
| **C** | High | **C1:** 6 Figure 9 configs (`B ∈ {1,4}, N ∈ {32,96,192}` het, `P=512`, 36 distinct model-derived SmolLM3-3B layers). **C2:** 30 naturally captured SmolLM3-3B verification steps (`P_natural=31–159`). Backends: `GW/DFS/Bitmap v3`, `SDPA`, `Spancast`, `FlashMask-4 Native` (GPU & CPU prep), `FastTree`, `BinFlash` | 5 | Session 0: FP64 dense checks (`max_abs ≤ 0.05, rel_l2 ≤ 0.015`), bit-exact (`0.0`) GPU-vs-CPU FlashMask index check; incompatible baselines logged and skipped |
| **D** | Secondary | All 6 SIDECAR checkpoints (`Beauty s1..3`, `Sports s1..3`), `B=64` online, `N_draft=500`, IEEE FP32, 16 disjoint batches (`1,024` held-out users), `GW/DFS/Bitmap v3`, `FlexAttention`, `SDPA` | 5 | Exact top-10 set and ordered top-10 agreement against 1,024-user exhaustive FP64 references, certification & fallback counts |
| **E** | Secondary | Architectural negative controls: `D=128 r=1`, `D=128 r=4`, `D=512 r=2` (`skewed` tree, `P=256`, BF16), `GW/DFS/Bitmap v3`, `SDPA`, `FlexAttention` | 5 | Static `cuobjdump` regs/spills/SMEM/SASS MMA & LDL/STL counts + inexpensive `ncu` permission probe |

## 4. Statistical Protocol and Reporting Discipline

- **No cross-architecture pooling:** Ada, H100, and B200 are reported and analyzed strictly separately.
- **Sampling hierarchy disclosure:** Five fresh OS subprocess sessions inside one cloud GPU allocation quantify within-allocation process repeatability and do not constitute five independent cloud allocations.
- **Interaction reconciliation (Section 10.3):** Both the pre-registered attention-only interaction (`I_exec`) and the post-protocol preparation-inclusive interaction (`I_incl`) are computed and reported with two-way cluster bootstrap 95% CIs (`10,000` resamples over sessions and traces) and 5-session `[min, max]` ranges.
- **Speedup direction:** Consistently `S = T_reference / T_tested` (`> 1.0` favors the named tested implementation).
