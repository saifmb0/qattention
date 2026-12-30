"""CPU-only verification tests for QAttention public release (no GPU required)."""
from __future__ import annotations

import hashlib
import importlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_public_data_manifest_checksums() -> None:
    manifest_path = ROOT / "PUBLIC_DATA_MANIFEST.json"
    assert manifest_path.exists(), "PUBLIC_DATA_MANIFEST.json missing"
    manifest = json.loads(manifest_path.read_text())
    files = manifest["files"]
    assert len(files) >= 200, f"Unexpectedly few data files: {len(files)}"
    for rel, meta in files.items():
        p = ROOT / rel
        assert p.exists(), f"Missing data file: {rel}"
        h = hashlib.sha256(p.read_bytes()).hexdigest()
        assert h == meta["sha256"], f"Checksum mismatch on {rel}"


def test_dfs_union_cardinality_identity() -> None:
    """Verify Proposition 1: |U_t| = depth(s) + |G_t| on the Figure 1 DFS tree."""
    parents = [0, 0, 1, 1, 1, 4, 4, 1, 0, 8, 8, 8]
    depths = [0, 1, 2, 2, 2, 3, 3, 2, 1, 2, 2, 2]

    def ancestors(i: int) -> set[int]:
        s = set()
        cur = i
        while True:
            s.add(cur)
            if parents[cur] == cur:
                break
            cur = parents[cur]
        return s

    for s in range(len(parents)):
        for c in range(1, len(parents) - s + 1):
            group = range(s, s + c)
            union = set().union(*(ancestors(i) for i in group))
            assert len(union) == depths[s] + c


def test_package_and_src_imports_cpu() -> None:
    """Verify core modules and release-safe src/ helpers parse and import cleanly."""
    assert (ROOT / "qattention" / "meta_cuda.cu").exists()
    assert (ROOT / "qattention" / "flashmask_meta_cuda.cu").exists()
    for mod in (
        "src.mlsys_tree_order",
        "src.journal_v2.synthetic_trees",
        "src.pragmatic.env_utils",
        "src.pragmatic.sidecar_v2_algos",
    ):
        m = importlib.import_module(mod)
        assert m is not None
