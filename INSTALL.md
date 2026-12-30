# Installation and Environment Guide

## 1. CPU-Only Reproduction Environment (No GPU Required)

To verify archived checksums, recompute all Tier-1 raw JSONL statistics, regenerate derived CSV tables, and build all 11 vector PDF figures:

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
pip install -e . --no-deps
CUDA_VISIBLE_DEVICES="" PYTHONDONTWRITEBYTECODE=1 python3 scripts/reproduce_cpu.py
```

## 2. GPU Kernel Execution Environment

Tested software stack across RTX 4000 Ada (`sm_89`), H100 80 GB (`sm_90`), and B200 (`sm_100`):

- **OS / Python:** Linux, Python 3.12
- **CUDA Toolkit:** CUDA 12.8 (`nvcc 12.8` required for JIT compilation of `qattention/meta_cuda.cu` and `qattention/flashmask_meta_cuda.cu`)
- **PyTorch / Triton:** `torch==2.8.0+cu128`, `triton==3.4.0`
- **Transformers:** `transformers==5.23.0` on all RTX 4000 Ada suites, H100 Blocks A–C, and B200 Blocks A–E; `transformers==5.27.1` on H100 Blocks D–E (standalone PyTorch retrieval and synthetic attention kernels)
- **Optional (Ada):** `flashinfer-python==0.6.8.post1`

Install PyTorch with CUDA 12.8 support, then install QAttention:

```bash
pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cu128
pip install -r requirements.txt
pip install -e . --no-deps
```

## 3. Non-Redistributable External Assets (for Full GPU Campaign Reproduction)

To re-run the end-to-end GPU benchmark harnesses in `scripts/benchmarks/`, obtain the following third-party assets from their original upstream sources:

- **Pretrained LLMs & Drafters:**
  - `HuggingFaceTB/SmolLM3-3B` (Hugging Face Hub)
  - Spancast coding drafter and Triton reference implementation (Su et al., 2026)
  - `google/gemma-4-E2B` (Hugging Face Hub, gated access)
- **Public Benchmarks & Datasets:**
  - Amazon Reviews 2014 5-core (`Beauty` and `Sports_and_Outdoors`, McAuley et al. / He & McAuley)
  - HumanEval, GSM8K, and MT-Bench prompt sets
- **Upstream Specialized Tree-Attention Baselines:**
  - **PaddlePaddle FlashMask FA2** (Ada): `paddlepaddle-gpu==3.3.1`
  - **Official FlashMask-4** (H100 / B200): `THVFLM/FlashMask` commit `5b1d0dc` with `nvidia-cutlass-dsl==4.5.2`
  - **FastTree**: upstream commit `167928b5`
  - **BinFlash**: upstream commit `24783174`

## 4. Supported Regimes and Known Limitations

- **Supported head dimensions:** $D \in \{16, 32, 64, 80, 96, 128, 160, 192, 256, 512\}$ (power-of-two padded internally).
- **Supported dtypes:** `torch.float32`, `torch.float16`, `torch.bfloat16` (online-softmax accumulation in FP32).
- **Node ordering:** Grouped Walk and the general hash-table bitmap builder accept arbitrary acyclic parent arrays; DFS Compact, the warp-ballot DFS bitmap builder, and FlashMask require depth-first preorder.
- **Capacity cap:** Bounded Bitmap Compaction uses $B_q = 16, C = 128$ (sufficient worst-case guarantee $d_{\max} \le 112$ under DFS preorder, $d_{\max} \le 7$ under arbitrary ordering) with deterministic fallback to DFS Compact (DFS) or Grouped Walk (non-DFS).
- **Single-GPU scope:** All kernels and benchmarks target single-GPU execution.
