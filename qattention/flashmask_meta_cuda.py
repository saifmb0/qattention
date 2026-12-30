"""Python ctypes wrapper and pre-wrapped zero-copy Paddle DLPack workspace for FlashMask CUDA metadata builders.

Compiles `flashmask_meta_cuda.cu` on demand with `nvcc -O3 -arch=sm_XX --shared -Xcompiler -fPIC`.
Executes asynchronously on PyTorch's current CUDA stream (shared with Paddle via `ExternalStream`)
with zero host synchronizations, zero H2D/D2H transfers, zero per-call allocations, and zero
per-call DLPack wrapping.
"""
from __future__ import annotations

import ctypes
import hashlib
import os
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Any

import torch

_LIB: ctypes.CDLL | None = None
_LIB_PATH: Path | None = None


def _nvcc_bin() -> str:
    return shutil.which("nvcc") or "/usr/local/cuda/bin/nvcc"


def get_flashmask_meta_lib() -> ctypes.CDLL:
    global _LIB, _LIB_PATH
    if _LIB is not None:
        return _LIB
    src = Path(__file__).with_name("flashmask_meta_cuda.cu")
    cc_maj, cc_min = torch.cuda.get_device_capability(0)
    arch = f"sm_{cc_maj}{cc_min}"
    src_hash = hashlib.sha256(src.read_bytes()).hexdigest()[:12]
    so_dir = Path(__file__).resolve().parent
    tmp_dir = Path(os.environ.get("TMPDIR", tempfile.gettempdir()))
    tmp_dir.mkdir(parents=True, exist_ok=True)
    so = so_dir / f"libflashmask_meta_{arch}_{src_hash}.so"
    if not so.exists():
        env = dict(os.environ)
        env["TMPDIR"] = env["TEMP"] = env["TMP"] = str(tmp_dir)
        cmd = [
            _nvcc_bin(), "-O3", f"-arch={arch}", "--shared",
            "-Xcompiler", "-fPIC", str(src), "-o", str(so),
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


class FlashMaskMetaWorkspace:
    """Preallocated torch.int32 buffers wrapped ONCE into Paddle tensors via zero-copy DLPack.

    Must be allocated/wrapped on the same active shared CUDA stream where kernels execute.
    Notice `out_stride_seq` lets the CUDA kernel write directly into `[B, 1, max_seq, C]` while
    Paddle receives `p_buf[:, :, :seq, :]` with zero allocation, zero copy, and zero per-call DLPack!
    """

    def __init__(self, B: int, max_seq: int, max_N: int, device: torch.device | str = "cuda"):
        import paddle

        self.B = int(B)
        self.max_seq = int(max_seq)
        self.max_N = int(max_N)
        self.device = torch.device(device)
        self.fm2_t = torch.empty((self.B, 1, self.max_seq, 2), dtype=torch.int32, device=self.device)
        self.fm1_t = torch.empty((self.B, 1, self.max_N, 1), dtype=torch.int32, device=self.device)
        self.fm2_p = paddle.utils.dlpack.from_dlpack(self.fm2_t)
        self.fm1_p = paddle.utils.dlpack.from_dlpack(self.fm1_t)

    def ensure_capacity(self, B: int, seq: int, N: int) -> None:
        import paddle

        if B != self.B or seq > self.max_seq or N > self.max_N:
            self.B = int(B)
            self.max_seq = max(self.max_seq, int(seq))
            self.max_N = max(self.max_N, int(N))
            self.fm2_t = torch.empty((self.B, 1, self.max_seq, 2), dtype=torch.int32, device=self.device)
            self.fm1_t = torch.empty((self.B, 1, self.max_N, 1), dtype=torch.int32, device=self.device)
            self.fm2_p = paddle.utils.dlpack.from_dlpack(self.fm2_t)
            self.fm1_p = paddle.utils.dlpack.from_dlpack(self.fm1_t)


def build_flashmask_2ch_cuda(
    depths_2d: torch.Tensor,
    P: int,
    *,
    ws: FlashMaskMetaWorkspace,
) -> tuple[torch.Tensor, Any]:
    """Build 2-channel FlashMask indices [B, 1, P+N, 2] int32 from GPU depths_2d [B, N] int32."""
    assert depths_2d.is_cuda and depths_2d.dtype == torch.int32 and depths_2d.is_contiguous()
    B, N = depths_2d.shape
    seq = P + N
    assert B == ws.B and seq <= ws.max_seq, f"Workspace mismatch: need B={B}, seq={seq}; have B={ws.B}, max_seq={ws.max_seq}"
    lib = get_flashmask_meta_lib()
    lib.launch_flashmask_2ch_dfs(
        ctypes.c_void_p(depths_2d.data_ptr()),
        ctypes.c_void_p(ws.fm2_t.data_ptr()),
        int(B), int(P), int(N), int(ws.max_seq),
        _stream_ptr(depths_2d.device),
    )
    if seq == ws.max_seq:
        return ws.fm2_t, ws.fm2_p
    return ws.fm2_t[:, :, :seq, :], ws.fm2_p[:, :, :seq, :]


def build_flashmask_1ch_cuda(
    depths_2d: torch.Tensor,
    *,
    ws: FlashMaskMetaWorkspace,
) -> tuple[torch.Tensor, Any]:
    """Build 1-channel FlashMask indices [B, 1, N, 1] int32 from GPU depths_2d [B, N] int32."""
    assert depths_2d.is_cuda and depths_2d.dtype == torch.int32 and depths_2d.is_contiguous()
    B, N = depths_2d.shape
    assert B == ws.B and N <= ws.max_N, f"Workspace mismatch: need B={B}, N={N}; have B={ws.B}, max_N={ws.max_N}"
    lib = get_flashmask_meta_lib()
    lib.launch_flashmask_1ch_dfs(
        ctypes.c_void_p(depths_2d.data_ptr()),
        ctypes.c_void_p(ws.fm1_t.data_ptr()),
        int(B), int(N), int(ws.max_N),
        _stream_ptr(depths_2d.device),
    )
    if N == ws.max_N:
        return ws.fm1_t, ws.fm1_p
    return ws.fm1_t[:, :, :N, :], ws.fm1_p[:, :, :N, :]


def build_flashmask_2ch_cuda_from_parents(
    parents_2d: torch.Tensor,
    P: int,
    *,
    ws: FlashMaskMetaWorkspace,
) -> tuple[torch.Tensor, Any]:
    """Build 2-channel FlashMask indices [B, 1, P+N, 2] int32 from GPU parents_2d [B, N] int32 only."""
    assert parents_2d.is_cuda and parents_2d.dtype == torch.int32 and parents_2d.is_contiguous()
    B, N = parents_2d.shape
    seq = P + N
    assert B == ws.B and seq <= ws.max_seq
    lib = get_flashmask_meta_lib()
    lib.launch_flashmask_2ch_dfs_from_parents(
        ctypes.c_void_p(parents_2d.data_ptr()),
        ctypes.c_void_p(ws.fm2_t.data_ptr()),
        int(B), int(P), int(N), int(ws.max_seq),
        _stream_ptr(parents_2d.device),
    )
    if seq == ws.max_seq:
        return ws.fm2_t, ws.fm2_p
    return ws.fm2_t[:, :, :seq, :], ws.fm2_p[:, :, :seq, :]


def build_flashmask_1ch_cuda_from_parents(
    parents_2d: torch.Tensor,
    *,
    ws: FlashMaskMetaWorkspace,
) -> tuple[torch.Tensor, Any]:
    """Build 1-channel FlashMask indices [B, 1, N, 1] int32 from GPU parents_2d [B, N] int32 only."""
    assert parents_2d.is_cuda and parents_2d.dtype == torch.int32 and parents_2d.is_contiguous()
    B, N = parents_2d.shape
    assert B == ws.B and N <= ws.max_N
    lib = get_flashmask_meta_lib()
    lib.launch_flashmask_1ch_dfs_from_parents(
        ctypes.c_void_p(parents_2d.data_ptr()),
        ctypes.c_void_p(ws.fm1_t.data_ptr()),
        int(B), int(N), int(ws.max_N),
        _stream_ptr(parents_2d.device),
    )
    if N == ws.max_N:
        return ws.fm1_t, ws.fm1_p
    return ws.fm1_t[:, :, :N, :], ws.fm1_p[:, :, :N, :]
