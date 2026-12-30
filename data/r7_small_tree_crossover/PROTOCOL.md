# Frozen Experimental Protocol — R7 Small-Tree Prefix × Execution Context Investigation

**Protocol ID:** `r7_small_tree_prefix_context_crossover_v1`  
**Status:** Frozen prior to any confirmatory GPU measurement (`2026-12-25`).  
**Hardware:** Local NVIDIA RTX 4000 Ada Generation (`sm_89`, 20 GB VRAM). Zero Modal/cloud spend.

## 1. Scientific Question

At $B = 1, N \approx 96$ on RTX 4000 Ada (`SmolLM3-3B`, BF16, $H_q = 16, H_{kv} = 4, D = 128, G_h = 4$), R6 observed opposite QAttention rankings between standalone 36-layer attention at $P = 512$ (favoring Grouped Walk or DFS Compact) and complete SmolLM3-3B verification over 30 captured steps at $P \in [31, 159]$ (favoring Bitmap Compaction 30/30). This experiment holds tree topology, realized $N$, compiled Triton kernels, flags, tensor layouts, and model-derived KV caches strictly identical across a 2 × 6 factorial crossing:
- **Prefix length:** $P \in \{32, 64, 128, 256, 512, 1024\}$
- **Execution context:** (1) `standalone_36l` (36 distinct model-derived post-RoPE per-layer $(Q, K_t, V_t)$ tensors + model-derived prefix KV slices) vs. (2) `interleaved_model` (complete 36-layer pretrained SmolLM3-3B verification)
- **Implementations:** `Grouped Walk` (`ours_gw_fused_v3`), `DFS Compact` (`ours_dfs_fused_v3`), `Bounded Bitmap Compaction` (`ours_orig_qattn_fused_v3`), all using identical flags (`fused_prefix=True`, `max_depth=128`, `gh=4`, `cap=128`).

## 2. Traces and Counterfactual Prefix Construction

We use all 30 independent held-out prompts (10 code, 10 natural language, 10 math; realized $N \in [77, 96]$, median 92; $d_{\max} \in [4, 22]$) from `.cache/artifacts/final_confirmation/smollm3_fixed_steps.json` (identical to Table S16 / Fig. 9b). For each trace, we preserve its exact DFS tree topology, node tokens, and depths across all six $P$ values, constructing exact-$P$ in-domain real SmolLM3-3B prefix token sequences ending with the trace's prompt context (last $P$ tokens when $P \le P_{\mathrm{nat}}$; real same-domain prompt tokens prepended when $P > P_{\mathrm{nat}}$). Prefill runs SmolLM3-3B's actual 36 layers at rotary positions $0 \dots P-1$, and tree nodes use valid rotary positions $P + \mathrm{depth}(i)$. Because fixed trees are evaluated across altered prefix lengths, this dataset is explicitly classified as a **controlled counterfactual workload** separate from naturally occurring closed-loop decoding.

## 3. Timing Boundaries and Anti-Contamination Controls

- All KV buffers are preallocated at fixed stride `max_seq = 1280` and sliced identically (`[:, :, :P]`) in both contexts.
- Every kernel specialization is warmed across all 6 prefix lengths and both contexts prior to measurement.
- Five independent fresh OS sessions (`session_id = 0..4`, seeds `97001..97405`) randomize prefix order per trace, randomize backend order per `(trace, P)`, and counterbalance context order (`standalone` vs. `interleaved` first).
- Primary interleaved verification timings (`verify_ev`, `total_step_hw`) are recorded **uninstrumented**. A separate post-pass collects per-layer CUDA-event attention times (`interleaved_attn_36l_ev`) without contaminating primary wall-clock timings.
- Pre-timing Session 0 gates verify all 3 kernels against an independent FP64 dense attention reference on 3 representative traces × 6 prefix lengths (layer 0 and layer 35), verify `0.0` bit-exact layer-0 output parity between standalone and interleaved contexts, and log full-model 36-layer argmax agreement against CUDA-masked SDPA across all 180 `(trace, P)` cells.

## 4. Statistical Analysis Plan

All speedups follow $S = T_{\mathrm{ref}} / T_{\mathrm{tested}}$ ($>1$ favors tested). Technical repeats collapse to one median per `(session, trace, P, context, backend)`. Cross-session/cross-prompt estimates use two-way cluster bootstrap geometric means and 95% CIs (`10,000` resamples over 5 sessions × 30 independent prompts simultaneously, fixed seed `20260701`), strict 5-session `[min, max]` ranges, and win counts (`k/30`, `k/150`). Context × prefix interaction is quantified via the matched attention speedup ratio $I_{\mathrm{attn}}(P) = S_{\mathrm{interleaved\_attn}}(P) / S_{\mathrm{standalone}}(P)$ and the difference-in-differences ratio between $P = 64$ and $P = 512$ across contexts, each with two-way cluster 95% CIs.
