# Third-Party Notices and Attribution

This repository contains original QAttention Triton kernels, single-launch CUDA C++ metadata builders, reproduction scripts, and archived experimental measurement records.

## Licensing Status

The earlier public snapshot on `main` did not include a top-level open-source license file. Authors will confirm and commit the final open-source license prior to journal publication.

## External Software, Models, and Datasets Not Redistributed

The following third-party models, datasets, and upstream attention baselines are referenced in `INSTALL.md` and `scripts/benchmarks/`, remain governed by their respective upstream licenses, and are **not** redistributed in this repository:

- **Pretrained model weights:** `HuggingFaceTB/SmolLM3-3B`, Spancast coding drafter weights, and Gemma 4 E2B.
- **Public datasets:** Amazon Reviews 2014 5-core (Beauty and Sports), HumanEval, GSM8K, and MT-Bench.
- **Upstream attention baselines:** PaddlePaddle 3.3.1 FlashMask FA2, official FlashMask-4 (`THVFLM/FlashMask@5b1d0dc`), FastTree (`167928b5`), BinFlash (`24783174`), and Spancast.
- **Trained retrieval checkpoints:** SIDECAR RQ-VAE tokenizers, 1.13M-parameter checkpoints, and cached draft skeletons (only aggregate summary statistics are archived under `data/sidecar_summaries/`).
