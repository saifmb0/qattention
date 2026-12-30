"""One-command CPU-only reproducibility verification for the QAttention public release.

Steps (zero GPU required; safe with CUDA_VISIBLE_DEVICES=""):
  1. Verify SHA-256 checksums of all archived evidence files in data/ against PUBLIC_DATA_MANIFEST.json.
  2. Tier-1 raw JSONL recomputation (A): recompute specialized shared-prefix (P=512) medians,
     timing-boundary residuals, fixed-vs-oracle summaries, and 30-step SmolLM3-3B CIs from raw JSONLs.
  3. Tier-1 raw JSONL recomputation (B): recompute matched Ada B=1, N in [77,96] prefix x context
     interaction analysis (900 cells) directly from raw JSONLs.
  4. Tier-1 raw JSONL recomputation (C): recompute Ada Exp B, H100 Blocks A-E, and B200 Blocks A-E
     cross-architecture analyses directly from raw JSONLs and verify exact JSON equality.
  5. Export machine-readable CSV tables into derived_tables/.
  6. Regenerate all 11 publication vector PDF figures into figures/ and verify 1:1 font sizes.
  7. Run CPU-only unit tests (tests/test_cpu_reproduction.py).
"""
from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def run(cmd: list[str], *, env: dict[str, str]) -> None:
    print(f">>> {' '.join(cmd)}")
    subprocess.check_call(cmd, cwd=str(ROOT), env=env)


def main() -> None:
    env = dict(os.environ)
    env["CUDA_VISIBLE_DEVICES"] = ""
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    env["PYTHONPATH"] = str(ROOT) + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")

    # 1. Verify data/ SHA-256 checksums
    manifest = json.loads((ROOT / "PUBLIC_DATA_MANIFEST.json").read_text())
    for rel, meta in sorted(manifest["files"].items()):
        p = ROOT / rel
        assert p.exists(), f"Missing data file: {rel}"
        assert sha256_file(p) == meta["sha256"], f"SHA-256 mismatch on {rel}"
    print(f"[PASS] Verified SHA-256 checksums for {len(manifest['files'])} files in data/.")

    # 2. Tier-1 raw JSONL recomputation (specialized shared-prefix)
    run([sys.executable, str(ROOT / "scripts/verify_raw_recomputation.py")], env=env)

    # 3. Tier-1 raw JSONL recomputation (small-tree prefix x context)
    r7_ana = ROOT / "data/r7_small_tree_crossover/r7_small_tree_analysis.json"
    pre_sha = sha256_file(r7_ana)
    run([sys.executable, str(ROOT / "scripts/analyze_r7_small_tree_crossover.py")], env=env)
    assert sha256_file(r7_ana) == pre_sha, "Recomputed r7_small_tree_analysis.json differed!"
    print("[PASS] Tier-1 small-tree raw JSONL recomputation bit-identical.")

    # 4. Tier-1 raw JSONL recomputation (Ada Exp B, H100 Blocks A-E, B200 Blocks A-E)
    r8_dir = ROOT / "data/r8_cross_arch"
    ana_script = ROOT / "scripts/analyze_r8_cross_arch.py"
    with tempfile.TemporaryDirectory(prefix="qattn_recompute_") as tmp:
        tmp_p = Path(tmp)
        out_ada = tmp_p / "analysis_ada_exp_b.json"
        run([sys.executable, str(ana_script), "--arch", "ada",
             "--exp-b-dir", str(r8_dir / "raw_ada/exp_b"), "--out", str(out_ada)], env=env)
        assert json.loads(out_ada.read_text()) == json.loads((r8_dir / "analysis_ada_exp_b.json").read_text())

        h100_comb = tmp_p / "h100_comb"
        h100_comb.mkdir()
        for blk in ("exp_a", "exp_b", "exp_c"):
            (h100_comb / blk).symlink_to((r8_dir / "raw_h100/r8_h100_confirm_v3_abc" / blk).resolve())
        for blk in ("exp_d", "exp_e"):
            (h100_comb / blk).symlink_to((r8_dir / "raw_h100/r8_h100_confirm_v1" / blk).resolve())
        out_h100 = tmp_p / "analysis_h100.json"
        run([sys.executable, str(ana_script), "--arch", "h100",
             "--run-dir", str(h100_comb), "--out", str(out_h100)], env=env)
        assert json.loads(out_h100.read_text()) == json.loads((r8_dir / "analysis_h100.json").read_text())

        out_b200 = tmp_p / "analysis_b200.json"
        run([sys.executable, str(ana_script), "--arch", "b200",
             "--run-dir", str(r8_dir / "raw_b200/r8_b200_confirm_v1"), "--out", str(out_b200)], env=env)
        assert json.loads(out_b200.read_text()) == json.loads((r8_dir / "analysis_b200.json").read_text())
    print("[PASS] Tier-1 Ada Exp B + H100 (A-E) + B200 (A-E) raw JSONL recomputations matched identically.")

    # 5. Export derived CSV tables
    run([sys.executable, str(ROOT / "scripts/export_tables_csv.py")], env=env)

    # 6. Regenerate all 11 vector PDF figures into figures/
    run([sys.executable, str(ROOT / "scripts/generate_figures.py")], env=env)
    sys.path.insert(0, str(ROOT / "scripts"))
    from check_pdf_fonts import inspect_pdf_fonts
    pdfs = sorted((ROOT / "figures").glob("*.pdf"))
    assert len(pdfs) == 11, f"Expected 11 figures, got {len(pdfs)}"
    for pdf in pdfs:
        info = inspect_pdf_fonts(pdf)
        assert abs(info["scale"] - 1.0) < 0.005, f"Scale mismatch: {pdf.name}"
        assert info["med_pt"] >= 8.0, f"Font too small: {pdf.name}"
    print("[PASS] Regenerated and verified 11/11 vector PDF figures in figures/.")

    # 7. Run CPU unit tests
    run([sys.executable, "-m", "pytest", "-q", "tests/test_cpu_reproduction.py"], env=env)
    print("\nPUBLIC CPU-ONLY REPRODUCTION COMPLETE — ALL CHECKS PASSED.")


if __name__ == "__main__":
    main()
