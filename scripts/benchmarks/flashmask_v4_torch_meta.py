"""Pure-PyTorch ctypes wrapper & preallocated workspace for single-launch GPU FlashMask 2ch/1ch CUDA builder.

Reuses the exact frozen CUDA C++ source `paper/clustercomputing_r4/scripts/flashmask_meta_cuda.cu`
(without any PaddlePaddle or DLPack dependency) for native PyTorch FlashMask-4 CuTe DSL kernels
on Hopper (SM90) and Blackwell (SM100). Compiles with `nvcc -O3 -arch=sm_XX` into TORCH_EXTENSIONS_DIR.
"""
from __future__ import annotations

import ctypes
import hashlib
import os
import shutil
import subprocess
from pathlib import Path

import torch

_LIB: ctypes.CDLL | None = None
_LIB_PATH: Path | None = None


def _nvcc_bin() -> str:
    return shutil.which("nvcc") or "/usr/local/cuda/bin/nvcc"


def get_flashmask_meta_lib(cu_src: Path | None = None) -> ctypes.CDLL:
    global _LIB, _LIB_PATH
    if _LIB is not None:
        return _LIB
    if cu_src is None:
        repo_root = Path(__file__).resolve().parents[2]
        cu_src = repo_root / "paper" / "clustercomputing_r4" / "scripts" / "flashmask_meta_cuda.cu"
    cc_maj, cc_min = torch.cuda.get_device_capability(0)
    arch = f"sm_{cc_maj}{cc_min}"
    src_hash = hashlib.sha256(cu_src.read_bytes()).hexdigest()[:12]
    ext_dir = Path(os.environ.get("TORCH_EXTENSIONS_DIR", "/tmp/torch_ext"))
    tmp_dir = Path(os.environ.get("TMPDIR", "/tmp"))
    ext_dir.mkdir(parents=True, exist_ok=True)
    tmp_dir.mkdir(parents=True, exist_ok=True)
    so = ext_dir / f"libflashmask_meta_torch_{arch}_{src_hash}.so"
    if not so.exists():
        env = dict(os.environ)
        env["TMPDIR"] = env["TEMP"] = env["TMP"] = str(tmp_dir)
        cmd = [
            _nvcc_bin(), "-O3", f"-arch={arch}", "--shared",
            "-Xcompiler", "-fPIC", str(cu_src), "-o", str(so),
        ]
        subprocess.check_call(cmd, env=env)
    lib = ctypes.CDLL(str(so))
    vp = ctypes.c_void_p
    ci = ctypes.c_int

    lib.launch_flashmask_2ch_dfs.argtypes = [vp, vp, ci, ci, ci, ci, vp]
    lib.launch_flashmask_2ch_dfs.restype = None

    lib.launch_flashmask_1ch_dfs.argtypes = [vp, vp, ci, ci, ci, vp]
    lib.launch_flashmask_1ch_dfs.restype = None

    lib.launch_flashmask_2ch_dfs_from_parents.argtypes = [vp, vp, ci, ci, ci, ci, vp]
    lib.launch_flashmask_2ch_dfs_from_parents.restype = None

    lib.launch_flashmask_1ch_dfs_from_parents.argtypes = [vp, vp, ci, ci, ci, vp]
    lib.launch_flashmask_1ch_dfs_from_parents.restype = None

    _LIB = lib
    _LIB_PATH = so
    return lib


def _stream_ptr(device: torch.device) -> ctypes.c_void_p:
    return ctypes.c_void_p(int(torch.cuda.current_stream(device).cuda_stream))


class TorchFlashMaskWorkspace:
    """Preallocated torch.int32 buffers for zero-alloc GPU FlashMask 2ch/1ch metadata."""

    def __init__(self, B: int, max_seq: int, max_N: int, device: torch.device | str = "cuda"):
        self.B = int(B)
        self.max_seq = int(max_seq)
        self.max_N = int(max_N)
        self.device = torch.device(device)
        self.fm2_t = torch.empty((self.B, 1, self.max_seq, 2), dtype=torch.int32, device=self.device)
        self.fm1_t = torch.empty((self.B, 1, self.max_N, 1), dtype=torch.int32, device=self.device)

    def ensure_capacity(self, B: int, seq: int, N: int) -> None:
        if B != self.B or seq > self.max_seq or N > self.max_N:
            self.B = int(B)
            self.max_seq = max(self.max_seq, int(seq))
            self.max_N = max(self.max_N, int(N))
            self.fm2_t = torch.empty((self.B, 1, self.max_seq, 2), dtype=torch.int32, device=self.device)
            self.fm1_t = torch.empty((self.B, 1, self.max_N, 1), dtype=torch.int32, device=self.device)


def build_flashmask_2ch_cuda_torch(
    depths_2d: torch.Tensor,
    P: int,
    *,
    ws: TorchFlashMaskWorkspace,
) -> torch.Tensor:
    """Build 2-channel FlashMask indices [B, 1, P+N, 2] int32 directly on GPU (zero host sync)."""
    assert depths_2d.is_cuda and depths_2d.dtype == torch.int32 and depths_2d.is_contiguous()
    B, N = depths_2d.shape
    seq = P + N
    assert B == ws.B and seq <= ws.max_seq
    lib = get_flashmask_meta_lib()
    lib.launch_flashmask_2ch_dfs(
        ctypes.c_void_p(depths_2d.data_ptr()),
        ctypes.c_void_p(ws.fm2_t.data_ptr()),
        int(B), int(P), int(N), int(ws.max_seq),
        _stream_ptr(depths_2d.device),
    )
    if seq == ws.max_seq:
        return ws.fm2_t
    return ws.fm2_t[:, :, :seq, :].contiguous() if B > 1 else ws.fm2_t[:, :, :seq, :]


def build_flashmask_2ch_cpu_torch(parents_2d: list[list[int]], P: int, device: torch.device) -> torch.Tensor:
    """CPU reference builder for 2-channel non-causal FlashMask [B, 1, P+N, 2] (LTS, UTE)."""
    import numpy as np
    from src.mlsys_tree_order import dfs_order

    B = len(parents_2d)
    N = len(parents_2d[0])
    arr = np.empty((B, 1, P + N, 2), dtype=np.int32)
    arr[:, 0, :P, 0] = N
    arr[:, 0, :P, 1] = 0
    for b in range(B):
        o = dfs_order(parents_2d[b])
        for k, end in enumerate(o.subtree_end):
            arr[b, 0, P + k, 0] = end
            arr[b, 0, P + k, 1] = k
    return torch.from_numpy(arr).to(device=device, non_blocking=False)
