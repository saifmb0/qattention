# R8 Experiment B: Execution-Context and CUDA Graph Causal Analysis (Ada / H100 / B200)

## 1. Research Question

Revision 7 established that at `B=1, N=77–96` on RTX 4000 Ada, standalone 36-layer microbenchmarks at `P ≤ 512` sit on a nearly flat `~1.9–2.1 ms` latency plateau favoring zero-metadata `Grouped Walk`, whereas interleaved `SmolLM3-3B` verification favors `Bitmap Compaction` (`1.42–1.50×` on attention at `P=32–64`). Host-launch serialization was proposed as a plausible hypothesis but remained untested. Experiment B performs a controlled eager-versus-CUDA-Graph intervention across **all three GPU architectures** (`RTX 4000 Ada`, `H100 80 GB`, `B200`).

## 2. Controlled Intervention and Dynamic Correctness Verification

- **Matched Geometry:** Pretrained `SmolLM3-3B` (`BF16, L=36, Hq=16, Hkv=4, D=128, Gh=4`), `B=1`, 6 preselected R7 traces (`idx ∈ {0, 7, 16, 19, 20, 27}`; 2 code, 2 nlg, 2 math; `N ∈ [92, 96]`, depth `9–22`, max ancestor union `21–33`), `P ∈ {64, 512, 1024}`, 5 fresh OS sessions per GPU.
- **Full Prep-Inclusive Capture:** Because `N ≤ 128` statically satisfies capacity `C = 128` with zero D2H overflow synchronization, both `build_orig_qattn_meta_dfs_cuda` and `build_anc_table_cuda` capture cleanly inside `torch.cuda.CUDAGraph()` alongside all 36 attention layers (`100%` capture success across all 3 GPUs and all 3 implementations; capture cost `~106–130 ms` on Ada).
- **Dynamic Tree + Value Mutation Gate (Session 0):** On all three GPUs, we captured a prep-inclusive graph on `trace 0` (`code, N=96, depth=14, maxU=26`), mutated all 36 layers of `(Q, K_pref, V_pref, K_tree, V_tree)` AND overwrote `parents_2d`/`depths_2d` in-place with `trace 16` (`nlg, N=96, depth=22, maxU=33`), replayed the graph, and compared against fresh eager execution on `trace 16` and exact FP64 dense attention:
  - **Ada (`sm_89`):** 9/9 PASS, `max_mutated_graph_vs_eager = 0.0`, `max_mutated_vs_fp64 = 0.003447`.
  - **H100 (`sm_90`):** 9/9 PASS, `max_mutated_graph_vs_eager = 0.0`, `max_mutated_vs_fp64 = 0.003681`.
  - **B200 (`sm_100`):** 9/9 PASS, `max_mutated_graph_vs_eager = 0.0`, `max_mutated_vs_fp64 = 0.002206`.
  This rules out stale metadata reuse or fixed-mask specialization.

## 3. Cross-Architecture Results (Prep-Inclusive 36-Layer Host Wall Time)

| Arch | `P` | Eager `GW / DFS / Bit` (µs) | Graph `GW / DFS / Bit` (µs) | Bitmap Graph Speedup (95% CI) | Eager `Bit/GW` (wins/30) | Graph `Bit/GW` (wins/30) |
|---|---:|---|---|---:|---:|---:|
| **Ada** | 64 | 1571 / 1676 / 1724 | 740 / 414 / **305** | `5.44×` `[4.99, 5.70]` | `0.910×` (0/30) | **`2.380×`** (30/30) |
| **Ada** | 512 | 1728 / 1702 / 1762 | 1653 / 1373 / **1237** | `1.41×` `[1.36, 1.47]` | `0.997×` (11/30) | **`1.338×`** (30/30) |
| **Ada** | 1024 | 2672 / 2521 / **2369** | 2604 / 2412 / **2245** | `1.05×` `[1.04, 1.07]` | `1.150×` (30/30) | **`1.178×`** (30/30) |
| **H100** | 64 | 1676 / 1800 / 1860 | 552 / 397 / **261** | `6.93×` `[6.52, 7.19]` | `0.901×` (0/30) | **`2.115×`** (30/30) |
| **H100** | 512 | 1694 / 1825 / 1883 | 1265 / 1166 / **969** | `1.93×` `[1.88, 1.97]` | `0.898×` (0/30) | **`1.314×`** (30/30) |
| **H100** | 1024 | 2135 / 2111 / **1911** | 2044 / 2004 / **1748** | `1.09×` `[1.08, 1.09]` | `1.126×` (30/30) | **`1.179×`** (30/30) |
| **B200** | 64 | 1027 / 1098 / 1128 | 506 / 285 / **258** | `4.26×` `[3.97, 4.44]` | `0.907×` (0/30) | **`1.981×`** (30/30) |
| **B200** | 512 | 1108 / 1114 / 1142 | 1067 / 819 / **795** | `1.42×` `[1.38, 1.45]` | `0.993×` (11/30) | **`1.347×`** (30/30) |
| **B200** | 1024 | 1922 / 1693 / **1648** | 1882 / 1641 / **1583** | `1.04×` `[1.04, 1.04]` | `1.187×` (30/30) | **`1.209×`** (30/30) |

## 4. Causal Interpretation and Methodological Qualifications

1. **Host-submission serialization is directly confirmed as the primary driver of the standalone plateau and ranking reversal.** Under CUDA Graph replay, the artificial `~1.0–1.9 ms` flat floor disappears completely on every architecture (`305 → 1237 → 2245 µs` on Ada; `261 → 969 → 1748 µs` on H100; `258 → 795 → 1583 µs` on B200), and `Bitmap Compaction` wins `30/30` trace-sessions at every prefix length on every GPU (`1.98–2.38×` faster than `Grouped Walk` at `P=64`).
2. **Why eager interleaved verification diverges between Ada and Hopper/Blackwell:** On Ada, slower non-attention layers (`~26.5 ms` step) keep the GPU stream busy while Python submits attention kernels asynchronously, exposing device-side execution order (`Bitmap > DFS > GW`). On H100 (`~14.0 ms` step) and B200 (`~8.5 ms` step), non-attention layers execute 2–3× faster, shrinking the host-dispatch hiding window so eager full-step wall time reverts to favoring zero-metadata `Grouped Walk` (`1.01–1.02×` over Bitmap).
3. **Qualification:** CUDA Graph replay alters kernel launch pacing and command-processor scheduling in addition to removing Python/Triton host submission; without hardware performance counters, we attribute the measured change to launch-and-dispatch overhead elimination rather than claiming direct measurements of cache residency or SM occupancy.
