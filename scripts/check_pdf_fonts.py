"""Verify actual embedded PDF font sizes of generated figures scaled to sn-jnl \textwidth (370.61 bp = 5.1474 in)."""
from __future__ import annotations

import re
import sys
import zlib
from pathlib import Path

TARGET_WIDTH_BP = 370.61  # 31pc = 372.0 TeX pt = 370.61 bp


def pdf_media_width_bp(data: bytes) -> float:
    m = re.search(rb"/MediaBox\s*\[\s*([\d.\-]+)\s+([\d.\-]+)\s+([\d.\-]+)\s+([\d.\-]+)\s*\]", data)
    if not m:
        raise ValueError("MediaBox not found")
    return float(m.group(3)) - float(m.group(1))


def inspect_pdf_fonts(path: Path) -> dict:
    raw = path.read_bytes()
    w_bp = pdf_media_width_bp(raw)
    scale = TARGET_WIDTH_BP / w_bp
    sizes = []
    # Also scan nested streams (matplotlib uses compressed content streams and Form XObjects)
    for m in re.finditer(rb"stream\r?\n(.*?)\r?\nendstream", raw, re.S):
        body = m.group(1)
        try:
            dec = zlib.decompress(body)
        except Exception:
            dec = body
        # Track active text matrix scale (a, d) before Tf? matplotlib emits `s 0 0 s tx ty Tm` with `/F1 1 Tf`
        # OR `/F1 9.5 Tf`! Parse BOTH patterns accurately!
        text = dec.decode("latin1", errors="ignore")
        # Split by BT ... ET blocks
        for blk in re.findall(r"BT\s+(.*?)\s+ET", text, re.S):
            tm_scale = 1.0
            cur_tf = None
            for tok in re.finditer(
                r"([\d.\-]+)\s+([\d.\-]+)\s+([\d.\-]+)\s+([\d.\-]+)\s+[\d.\-]+\s+[\d.\-]+\s+Tm"
                r"|/F\d+\s+([\d.]+)\s+Tf"
                r"|[\(\<][^\)\>]+[\)\>]\s*Tj|\[.*?\]\s*TJ",
                blk,
                re.S,
            ):
                if tok.group(1) is not None:
                    a, b, c, d = map(float, tok.groups()[:4])
                    tm_scale = max((a * a + b * b) ** 0.5, (c * c + d * d) ** 0.5)
                elif tok.group(5) is not None:
                    cur_tf = float(tok.group(5))
                else:
                    if cur_tf is not None:
                        eff = cur_tf * tm_scale
                        if eff > 0.1:
                            sizes.append(eff * scale)
    if not sizes:
        return {"file": path.name, "width_bp": round(w_bp, 2), "scale": round(scale, 4), "count": 0}
    return {
        "file": path.name,
        "width_bp": round(w_bp, 2),
        "scale": round(scale, 4),
        "count": len(sizes),
        "min_pt": round(min(sizes), 2),
        "p05_pt": round(sorted(sizes)[int(0.05 * (len(sizes) - 1))], 2),
        "med_pt": round(sorted(sizes)[len(sizes) // 2], 2),
        "max_pt": round(max(sizes), 2),
        "below_7_5": sum(1 for s in sizes if s < 7.5),
    }


def main() -> None:
    fig_dir = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("paper/clustercomputing_r3/figures")
    bad = 0
    for p in sorted(fig_dir.glob("*.pdf")):
        info = inspect_pdf_fonts(p)
        flag = "OK" if info.get("min_pt", 0) >= 7.5 else "SMALL"
        if flag != "OK":
            bad += 1
        print(f"[{flag:5s}] {info}")
    if bad:
        sys.exit(1)


if __name__ == "__main__":
    main()
