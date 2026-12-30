"""Python ctypes wrapper & preallocated workspace for `libqattn_meta_v2.so`.

Compiles `meta_cuda.cu` via `nvcc -O3 -arch=sm_XX` into `TORCH_EXTENSIONS_DIR` on demand
(never writes to repo source or root `/`). Executes asynchronously on PyTorch's current
CUDA stream with ZERO host synchronizations or `.item()` calls!
"""
from __future__ import annotations

import ctypes
import hashlib
import math
import os
import shutil
import subprocess
from pathlib import Path

import torch

_LIB: ctypes.CDLL | None = None
_LIB_PATH: Path | None = None


def _nvcc_bin() -> str:
    return shutil.which("nvcc") or "/usr/local/cuda/bin/nvcc"


def get_meta_lib() -> ctypes.CDLL:
    global _LIB, _LIB_PATH
    if _LIB is not None:
        return _LIB
    src = Path(__file__).with_name("meta_cuda.cu")
    cc_maj, cc_min = torch.cuda.get_device_capability(0)
    arch = f"sm_{cc_maj}{cc_min}"
    src_hash = hashlib.sha256(src.read_bytes()).hexdigest()[:12]
    ext_dir = Path(os.environ.get("TORCH_EXTENSIONS_DIR", str(Path(__file__).resolve().parents[2] / ".cache" / "work_tmp" / "torch_ext")))
    tmp_dir = Path(os.environ.get("TMPDIR", str(ext_dir.parent / "tmp")))
    ext_dir.mkdir(parents=True, exist_ok=True)
    tmp_dir.mkdir(parents=True, exist_ok=True)
    so = ext_dir / f"libqattn_meta_v2_{arch}_{src_hash}.so"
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

    lib.launch_orig_qattn_meta_dfs.argtypes = [vp, vp, vp, vp, vp, vp, ci, ci, ci, ci, ci, ci, vp]
    lib.launch_orig_qattn_meta_dfs.restype = None

    lib.launch_orig_qattn_meta_general.argtypes = [vp, vp, vp, vp, vp, ci, ci, ci, ci, ci, ci, vp]
    lib.launch_orig_qattn_meta_general.restype = None

    lib.launch_orig_qattn_nocomp_meta.argtypes = [vp, vp, vp, vp, ci, ci, ci, ci, ci, ci, vp]
    lib.launch_orig_qattn_nocomp_meta.restype = None

    lib.launch_anc_table_dfs.argtypes = [vp, vp, vp, ci, ci, ci, ci, ci, vp]
    lib.launch_anc_table_dfs.restype = None

    lib.launch_sdpa_mask.argtypes = [vp, vp, ci, ci, ci, vp]
    lib.launch_sdpa_mask.restype = None

    lib.launch_spancast_bitmask.argtypes = [vp, vp, ci, ci, ci, vp]
    lib.launch_spancast_bitmask.restype = None

    _LIB = lib
    _LIB_PATH = so
    return lib


def _stream_ptr(device: torch.device) -> ctypes.c_void_p:
    return ctypes.c_void_p(int(torch.cuda.current_stream(device).cuda_stream))


class MetaWorkspace:
    """Reusable GPU workspace eliminating repeated buffer allocations across calls/layers."""

    def __init__(self, device: torch.device | str = "cuda"):
        self.device = torch.device(device)
        self._bufs: dict[str, torch.Tensor] = {}

    def _get(self, name: str, shape: tuple[int, ...], dtype: torch.dtype) -> torch.Tensor:
        need = 1
        for d in shape:
            need *= d
        cur = self._bufs.get(name)
        if cur is None or cur.dtype != dtype or cur.device != self.device or cur.numel() < need:
            cur = torch.empty(need, dtype=dtype, device=self.device)
            self._bufs[name] = cur
        return cur[:need].view(*shape)

    def get_qattn_meta(self, B: int, G: int, cap: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        keys = self._get("keys", (B, G, cap), torch.int32)
        bits = self._get("bits", (B, G, cap), torch.int64)
        lens = self._get("lens", (B, G), torch.int32)
        ov = self._get("ov", (1,), torch.int32)
        ov.zero_()
        return keys, bits, lens, ov

    def get_anc_table(self, B: int, G: int, max_anc: int) -> torch.Tensor:
        return self._get("anc", (B, G, max_anc), torch.int32)

    def get_sdpa_mask(self, B: int, N: int, P: int) -> torch.Tensor:
        return self._get("sdpa_mask", (B, 1, N, P + N), torch.bool)

    def get_spancast_masks(self, B: int, N: int, nw: int) -> torch.Tensor:
        return self._get("spancast_masks", (B * N, nw), torch.int32)


def build_orig_qattn_meta_dfs_cuda(
    parents_2d: torch.Tensor,
    depths_2d: torch.Tensor,
    *,
    bq: int = 16,
    gh: int = 1,
    cap: int = 128,
    ws: MetaWorkspace | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Zero-sync DFS-ordered compacted bitmap metadata builder.

    Returns `(keys [B,G,cap], bits [B,G,cap], lens [B,G], overflow_flag [1])`.
    Caller decides whether to sync `overflow_flag.item()` (only needed when overflow is possible!).
    """
    assert bq * gh <= 64 and bq <= 32
    B, N = parents_2d.shape
    G = math.ceil(N / bq)
    p_c = parents_2d.contiguous()
    d_c = depths_2d.contiguous()
    if ws is not None:
        keys, bits, lens, ov = ws.get_qattn_meta(B, G, cap)
    else:
        keys = torch.empty((B, G, cap), dtype=torch.int32, device=p_c.device)
        bits = torch.empty((B, G, cap), dtype=torch.int64, device=p_c.device)
        lens = torch.empty((B, G), dtype=torch.int32, device=p_c.device)
        ov = torch.zeros((1,), dtype=torch.int32, device=p_c.device)
    get_meta_lib().launch_orig_qattn_meta_dfs(
        ctypes.c_void_p(p_c.data_ptr()),
        ctypes.c_void_p(d_c.data_ptr()),
        ctypes.c_void_p(keys.data_ptr()),
        ctypes.c_void_p(bits.data_ptr()),
        ctypes.c_void_p(lens.data_ptr()),
        ctypes.c_void_p(ov.data_ptr()),
        B, N, G, bq, gh, cap,
        _stream_ptr(p_c.device),
    )
    return keys, bits, lens, ov


def build_orig_qattn_meta_general_cuda(
    parents_2d: torch.Tensor,
    *,
    bq: int = 16,
    gh: int = 1,
    cap: int = 128,
    ws: MetaWorkspace | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Zero-sync arbitrary-ordering (DFS/BFS/random) compacted bitmap metadata builder."""
    assert bq * gh <= 64 and bq <= 32
    B, N = parents_2d.shape
    G = math.ceil(N / bq)
    p_c = parents_2d.contiguous()
    if ws is not None:
        keys, bits, lens, ov = ws.get_qattn_meta(B, G, cap)
    else:
        keys = torch.empty((B, G, cap), dtype=torch.int32, device=p_c.device)
        bits = torch.empty((B, G, cap), dtype=torch.int64, device=p_c.device)
        lens = torch.empty((B, G), dtype=torch.int32, device=p_c.device)
        ov = torch.zeros((1,), dtype=torch.int32, device=p_c.device)
    get_meta_lib().launch_orig_qattn_meta_general(
        ctypes.c_void_p(p_c.data_ptr()),
        ctypes.c_void_p(keys.data_ptr()),
        ctypes.c_void_p(bits.data_ptr()),
        ctypes.c_void_p(lens.data_ptr()),
        ctypes.c_void_p(ov.data_ptr()),
        B, N, G, bq, gh, cap,
        _stream_ptr(p_c.device),
    )
    return keys, bits, lens, ov


def build_orig_qattn_nocomp_meta_cuda(
    parents_2d: torch.Tensor,
    *,
    bq: int = 16,
    gh: int = 1,
    bk: int | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Dense uncompacted control in exact same `(keys, bits, lens)` layout (zero Python loops)."""
    assert bq * gh <= 64 and bq <= 32
    B, N = parents_2d.shape
    G = math.ceil(N / bq)
    bk_v = bk if bk is not None else max(16, 1 << (N - 1).bit_length())
    p_c = parents_2d.contiguous()
    keys = torch.empty((B, G, bk_v), dtype=torch.int32, device=p_c.device)
    bits = torch.empty((B, G, bk_v), dtype=torch.int64, device=p_c.device)
    lens = torch.empty((B, G), dtype=torch.int32, device=p_c.device)
    get_meta_lib().launch_orig_qattn_nocomp_meta(
        ctypes.c_void_p(p_c.data_ptr()),
        ctypes.c_void_p(keys.data_ptr()),
        ctypes.c_void_p(bits.data_ptr()),
        ctypes.c_void_p(lens.data_ptr()),
        B, N, G, bq, gh, bk_v,
        _stream_ptr(p_c.device),
    )
    return keys, bits, lens


def build_anc_table_cuda(
    parents_2d: torch.Tensor,
    depths_2d: torch.Tensor,
    *,
    bq: int = 16,
    max_anc: int,
    ws: MetaWorkspace | None = None,
) -> torch.Tensor:
    """Zero-sync 1-launch DFS strict-ancestor table `[B, G, max_anc]`."""
    B, N = parents_2d.shape
    G = math.ceil(N / bq)
    ma = max(1, int(max_anc))
    p_c = parents_2d.contiguous()
    d_c = depths_2d.contiguous()
    anc = ws.get_anc_table(B, G, ma) if ws is not None else torch.empty((B, G, ma), dtype=torch.int32, device=p_c.device)
    get_meta_lib().launch_anc_table_dfs(
        ctypes.c_void_p(p_c.data_ptr()),
        ctypes.c_void_p(d_c.data_ptr()),
        ctypes.c_void_p(anc.data_ptr()),
        B, N, G, bq, ma,
        _stream_ptr(p_c.device),
    )
    return anc


def build_sdpa_mask_cuda(
    parents_2d: torch.Tensor,
    pref_len: int,
    *,
    ws: MetaWorkspace | None = None,
) -> torch.Tensor:
    """Symmetric 1-launch GPU bool mask `[B, 1, N, P + N]` for released PyTorch SDPA."""
    B, N = parents_2d.shape
    p_c = parents_2d.contiguous()
    m = ws.get_sdpa_mask(B, N, pref_len) if ws is not None else torch.empty((B, 1, N, pref_len + N), dtype=torch.bool, device=p_c.device)
    get_meta_lib().launch_sdpa_mask(
        ctypes.c_void_p(p_c.data_ptr()),
        ctypes.c_void_p(m.data_ptr()),
        B, N, pref_len,
        _stream_ptr(p_c.device),
    )
    return m


def build_spancast_bitmask_cuda(
    parents_2d: torch.Tensor,
    *,
    ws: MetaWorkspace | None = None,
) -> torch.Tensor:
    """Symmetric 1-launch packed int32 ancestor bitmask `[B * N, NW]` for Spancast."""
    B, N = parents_2d.shape
    nw = math.ceil(N / 32)
    p_c = parents_2d.contiguous()
    m = ws.get_spancast_masks(B, N, nw) if ws is not None else torch.empty((B * N, nw), dtype=torch.int32, device=p_c.device)
    get_meta_lib().launch_spancast_bitmask(
        ctypes.c_void_p(p_c.data_ptr()),
        ctypes.c_void_p(m.data_ptr()),
        B, N, nw,
        _stream_ptr(p_c.device),
    )
    return m
