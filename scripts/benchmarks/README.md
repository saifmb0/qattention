# GPU Reference Harnesses (Not Standalone CPU Scripts)

These two scripts are preserved verbatim from the GPU experimental harness used to generate the shared-prefix specialized-baseline records in `data/specialized_r4/`:

- `validate_flashmask_gpu_meta.py` — Validates the single-launch CUDA C++ FlashMask index builder (`src/flashmask_meta_cuda.cu`) across 180 speculative trees, 30 SmolLM3-3B steps, 4 heterogeneous batches, 12 boundary shapes, and 9 FP64 attention checks.
- `bench_specialized_r4.py` — Five-session `P=512` (12 configs × 11 backends) and pretrained SmolLM3-3B (30 steps × 11 backends) benchmark runner.

## Requirements

These scripts are **reference harnesses** and do **not** run inside the standalone CPU-only artifact environment. Executing them requires:

1. An NVIDIA GPU with CUDA 12.8 and the Python/Triton/FlashInfer stack listed in `../../INSTALL.md`.
2. The full workspace layout containing upstream baseline repositories (`.cache/upstream/Spancast`, `.cache/paddle_flashmask_cu126_v1/`, FastTree `167928b5`, BinFlash `24783174`).
3. Downloaded `HuggingFaceTB/SmolLM3-3B` weights and captured speculative tree inputs (`results/final_confirmation/independent_spec_trees.jsonl`).
