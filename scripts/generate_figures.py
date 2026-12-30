"""Generate all publication-size (1:1 scale, 5.1474 in = 31pc) vector PDF figures for R7.

Every figure is authored at exact `sn-jnl` single-column `\\textwidth` (372.0 TeX pt = 370.61 bp = 5.1474 in)
without `bbox_inches="tight"`, ensuring literal 1.000x inclusion scale so every matplotlib font renders at
>= 8.0 pt median printed size. All empirical data come strictly read-only from frozen JSON artifacts.
"""
from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D
from matplotlib.patches import FancyBboxPatch, Rectangle
from matplotlib.ticker import NullFormatter
import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent
DATA_ROOT = SCRIPT_DIR.parent / "data"
FIG_DIR = SCRIPT_DIR.parent / "figures"

FIG_DIR.mkdir(parents=True, exist_ok=True)

FIG_W = 372.0 / 72.27  # 5.1474 in (exact sn-jnl 31pc textwidth)

# Unified Okabe-Ito colorblind-safe and grayscale-distinguishable palette
COL = {
    "gw": "#0072B2",        # Grouped Walk (blue)
    "gw_split": "#56B4E9",  # Grouped Walk split (sky blue)
    "dfs": "#009E73",       # DFS Compact (green)
    "oq": "#D55E00",        # Bitmap Compaction (orange/vermilion)
    "sdpa": "#595959",      # Dense masked SDPA (neutral gray)
    "flex": "#CC79A7",      # FlexAttention (reddish purple)
    "spancast": "#E69F00",  # Spancast (amber)
    "fmn": "#332288",       # FlashMask Native (indigo)
    "fms": "#882255",       # FlashMask Split (wine)
    "ft": "#117733",        # FastTree (dark green-teal)
    "bf": "#88419D",        # BinFlash (purple)
    "beam64": "#56B4E9",    # Approx Beam W=64
    "beam256": "#1B4F72",   # Approx Beam W=256
    "triv": "#999999",      # Constant 1.0x
    "ftree": "#56B4E9",     # Tree-only model
    "meta": "#D55E00",      # Meta-inclusive model
    "pt_meta": "#B2182B",   # PyTorch metadata penalty (crimson)
}

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 8.4,
    "axes.titlesize": 8.9,
    "axes.titleweight": "bold",
    "axes.labelsize": 8.6,
    "xtick.labelsize": 8.1,
    "ytick.labelsize": 8.1,
    "legend.fontsize": 8.0,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.linewidth": 0.75,
    "axes.grid": True,
    "grid.alpha": 0.22,
    "grid.linewidth": 0.5,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "savefig.bbox": None,
})


def load_json(rel: str):
    return json.loads((DATA_ROOT / rel).read_text())


def save(fig, name: str):
    out = FIG_DIR / name
    fig.savefig(out, format="pdf")
    plt.close(fig)
    print(f"Saved {out.name} ({out.stat().st_size:,} B)")


def _ancestors(parents: list[int], node: int) -> list[int]:
    chain = []
    cur = node
    while True:
        chain.append(cur)
        if parents[cur] == cur:
            break
        cur = parents[cur]
    return chain


# ---------------------------------------------------------------------------
# Figure 1: Understanding ancestor sparsity and key compaction (12-node tree)
# ---------------------------------------------------------------------------
def make_fig1():
    parents = [0, 0, 1, 1, 1, 4, 4, 1, 0, 8, 8, 8]
    group = [4, 5, 6, 7]
    n_nodes = len(parents)
    bq = len(group)

    children = {i: [] for i in range(n_nodes)}
    for i in range(1, n_nodes):
        children[parents[i]].append(i)
    dfs_order = []
    def _dfs(u: int):
        dfs_order.append(u)
        for c in children[u]:
            _dfs(c)
    _dfs(0)
    assert dfs_order == list(range(n_nodes))

    anc_map = {i: _ancestors(parents, i) for i in range(n_nodes)}
    union_keys = sorted({k for q in group for k in anc_map[q]})
    strict_anc = sorted(set(anc_map[group[0]]) - {group[0]})
    unrelated = [i for i in range(n_nodes) if i not in union_keys]
    assert union_keys == [0, 1, 4, 5, 6, 7]
    assert strict_anc == [0, 1]
    assert unrelated == [2, 3, 8, 9, 10, 11]

    vis_full = np.zeros((bq, n_nodes), dtype=int)
    for r, q in enumerate(group):
        aset = set(anc_map[q])
        for c in range(n_nodes):
            vis_full[r, c] = 1 if c in aset else 0
    vis_comp = vis_full[:, union_keys]
    assert int(vis_full.sum()) == 14 and int(vis_comp.sum()) == 14
    bits_lbl = ["".join(str(vis_comp[r, c]) for r in range(bq)) for c in range(len(union_keys))]
    assert bits_lbl == ["1111", "1111", "1110", "0100", "0010", "0001"]
    visits = Counter(k for q in group for k in anc_map[q])
    assert visits[0] == 4 and visits[1] == 4 and visits[4] == 3

    fig = plt.figure(figsize=(FIG_W, 5.30))
    gs = fig.add_gridspec(2, 2, left=0.03, right=0.985, top=0.942, bottom=0.025,
                          hspace=0.25, wspace=0.18, width_ratios=[1.00, 1.08], height_ratios=[1.05, 1.05])

    # ---- Panel (a): 12-node DFS candidate tree + shared prefix ----
    ax = fig.add_subplot(gs[0, 0])
    ax.set_xlim(-0.2, 6.2)
    ax.set_ylim(-0.42, 4.38)
    ax.axis("off")
    ax.set_title("(a) Candidate tree (N=12, DFS)", pad=4, fontsize=8.6)

    ax.add_patch(FancyBboxPatch((0.25, 3.74), 5.50, 0.46, boxstyle="round,pad=0.03,rounding_size=0.08",
                                fc="#EAECEF", ec="#555555", lw=0.85))
    ax.text(3.00, 3.97, "Shared prefix (P tokens)", ha="center", va="center", fontsize=8.0, fontweight="bold", color="#333333")
    ax.annotate("", xy=(3.00, 3.38), xytext=(3.00, 3.72), arrowprops=dict(arrowstyle="-|>", lw=0.95, color="#555555"))

    pos = {
        0: (3.00, 3.10),
        1: (1.75, 2.26),
        8: (4.75, 2.26),
        2: (0.32, 1.32),
        3: (1.02, 1.32),
        4: (2.05, 1.32),
        7: (3.15, 1.32),
        9: (4.05, 1.32),
        10: (4.75, 1.32),
        11: (5.45, 1.32),
        5: (1.62, 0.36),
        6: (2.48, 0.36),
    }
    ax.add_patch(FancyBboxPatch((1.26, 0.02), 2.26, 1.68, boxstyle="round,pad=0.02,rounding_size=0.12",
                                fc="#FFF7F0", ec=COL["oq"], ls="--", lw=1.0, zorder=0))
    ax.text(2.39, -0.24, r"Query group $G_t = \{4,5,6,7\}$", ha="center", va="center",
            fontsize=8.0, fontweight="bold", color=COL["oq"])

    for v in range(1, n_nodes):
        u = parents[v]
        in_union = (u in union_keys) and (v in union_keys)
        ax.plot([pos[u][0], pos[v][0]], [pos[u][1], pos[v][1]],
                color="#333333" if in_union else "#C5C8CE",
                lw=1.3 if in_union else 0.85,
                ls="-" if in_union else "--", zorder=1)

    for n, (x, y) in pos.items():
        if n in group:
            fc, ec, tc, lw, ls = "#FDE3D2", COL["oq"], "#7A2E00", 1.35, "-"
        elif n in strict_anc:
            fc, ec, tc, lw, ls = "#DCEEFB", COL["gw"], "#004670", 1.35, "-"
        else:
            fc, ec, tc, lw, ls = "#F2F3F5", "#A0A4AB", "#777777", 0.85, "--"
        ax.add_patch(plt.Circle((x, y), 0.255, fc=fc, ec=ec, lw=lw, ls=ls, zorder=2))
        ax.text(x, y, str(n), ha="center", va="center", fontsize=8.0,
                fontweight="bold" if n in union_keys else "normal", color=tc, zorder=3)

    ax.add_patch(plt.Circle((0.26, 3.06), 0.13, fc="#DCEEFB", ec=COL["gw"], lw=1.0))
    ax.text(0.48, 3.06, "Shared anc.", va="center", fontsize=8.0, color="#004670")
    ax.add_patch(plt.Circle((0.26, 2.64), 0.13, fc="#F2F3F5", ec="#A0A4AB", lw=0.85, ls="--"))
    ax.text(0.48, 2.64, "Unrelated", va="center", fontsize=8.0, color="#666666")

    # ---- Panel (b): Dense masked attention (4 x 12) ----
    ax = fig.add_subplot(gs[0, 1])
    ax.set_title("(b) Dense masked (4 × 12)", pad=4, fontsize=8.6)
    ax.set_xlim(-1.95, 12.15)
    ax.set_ylim(-1.75, 4.15)
    ax.axis("off")

    for r, q in enumerate(group):
        ax.text(-1.42, bq - 1 - r + 0.42, f"q{q}", ha="right", va="center", fontsize=8.0, color="#222222")
        ax.add_patch(Rectangle((-1.25, bq - 1 - r), 0.92, 0.82, fc="#D6D9DE", ec="#FFFFFF", lw=0.7))
        ax.text(-0.79, bq - 1 - r + 0.41, "P", ha="center", va="center", fontsize=8.0, color="#333333", fontweight="bold")

    for c in range(n_nodes):
        col_unused = c in unrelated
        if col_unused:
            ax.add_patch(Rectangle((c - 0.04, -0.06), 0.98, bq + 0.04, fc="#F8ECEC", ec="none", zorder=0))
        for r in range(bq):
            v = vis_full[r, c]
            if v:
                fc = COL["gw"] if c in strict_anc else COL["oq"]
                ax.add_patch(Rectangle((c, bq - 1 - r), 0.90, 0.82, fc=fc, ec="#FFFFFF", lw=0.7, zorder=2))
                ax.text(c + 0.45, bq - 1 - r + 0.41, "1", ha="center", va="center",
                        fontsize=8.0, color="white", fontweight="bold", zorder=3)
            else:
                fc = "#ECEEF2" if not col_unused else "#F3E4E4"
                ax.add_patch(Rectangle((c, bq - 1 - r), 0.90, 0.82, fc=fc, ec="#FFFFFF", lw=0.7, zorder=2))
                ax.text(c + 0.45, bq - 1 - r + 0.41, "·", ha="center", va="center",
                        fontsize=8.5, color="#B0B4BC", zorder=3)
        ax.text(c + 0.45, -0.32, str(c), ha="center", va="center", fontsize=7.8,
                color="#996666" if col_unused else "#111111",
                fontweight="normal" if col_unused else "bold")

    ax.text(5.20, -0.95, "14/48 visible (29.2%);\n6 columns entirely unused",
            ha="center", va="center", fontsize=8.0, color="#333333", linespacing=1.22)
    ax.annotate("", xy=(5.20, -1.72), xytext=(5.20, -1.38),
                arrowprops=dict(arrowstyle="-|>", color=COL["oq"], lw=1.25, mutation_scale=11))

    # ---- Panel (c): Direct traversal (Grouped Walk) ----
    ax = fig.add_subplot(gs[1, 0])
    ax.set_xlim(0.0, 5.2)
    ax.set_ylim(0.0, 4.25)
    ax.axis("off")
    ax.set_title("(c) Direct traversal (Grouped Walk)", pad=4, fontsize=8.6)
    ax.add_patch(FancyBboxPatch((0.06, 0.10), 5.08, 4.00, boxstyle="round,pad=0.04,rounding_size=0.12",
                                fc="#F4F9FD", ec=COL["gw"], lw=0.95))

    for ri, q in enumerate(group):
        y = 3.52 - ri * 0.72
        ax.text(0.22, y, f"q{q}:", va="center", ha="left", fontsize=8.1, fontweight="bold", color="#222222")
        chain = anc_map[q]
        for si, nd in enumerate(chain):
            x = 1.05 + si * 0.98
            fc = "#DCEEFB" if nd in strict_anc else "#FDE3D2"
            ec = COL["gw"] if nd in strict_anc else COL["oq"]
            ax.add_patch(FancyBboxPatch((x - 0.24, y - 0.20), 0.48, 0.40,
                                        boxstyle="round,pad=0.02,rounding_size=0.08", fc=fc, ec=ec, lw=0.95))
            ax.text(x, y, f"k{nd}", ha="center", va="center", fontsize=8.0, fontweight="bold", color="#222222")
            if si < len(chain) - 1:
                ax.annotate("", xy=(x + 0.71, y), xytext=(x + 0.27, y),
                            arrowprops=dict(arrowstyle="-|>", color="#555555", lw=0.85, mutation_scale=8))

    ax.add_patch(FancyBboxPatch((0.22, 0.26), 4.76, 0.68, boxstyle="round,pad=0.03,rounding_size=0.08",
                                fc="#FFFFFF", ec="#B8D4E8", lw=0.8))
    ax.text(2.60, 0.60, "0 metadata; 14 logical KV-row visits\nRepeated: k0 (4×), k1 (4×), k4 (3×)",
            ha="center", va="center", fontsize=8.0, color="#1D4E72", linespacing=1.24)

    # ---- Panel (d): Compacted attention (4 x 6) + bitmaps ----
    ax = fig.add_subplot(gs[1, 1])
    ax.set_xlim(-1.15, 6.15)
    ax.set_ylim(-2.45, 4.18)
    ax.axis("off")
    ax.set_title(r"(d) Compacted tile ($4 \times 6$, $|U_t|=6$)", pad=4, fontsize=8.6)

    for r, q in enumerate(group):
        ax.text(-0.20, bq - 1 - r + 0.41, f"q{q}", ha="right", va="center", fontsize=8.0, color="#222222")
        for c, k in enumerate(union_keys):
            v = vis_comp[r, c]
            if v:
                fc = COL["gw"] if k in strict_anc else COL["oq"]
                ax.add_patch(Rectangle((c, bq - 1 - r), 0.90, 0.82, fc=fc, ec="#FFFFFF", lw=0.75))
                ax.text(c + 0.45, bq - 1 - r + 0.41, "1", ha="center", va="center",
                        fontsize=8.0, color="white", fontweight="bold")
            else:
                ax.add_patch(Rectangle((c, bq - 1 - r), 0.90, 0.82, fc="#ECEEF2", ec="#FFFFFF", lw=0.75))
                ax.text(c + 0.45, bq - 1 - r + 0.41, "·", ha="center", va="center", fontsize=8.5, color="#A8ACB4")

    ax.text(-0.20, -0.44, r"$U_t$:", ha="right", va="center", fontsize=8.1, fontweight="bold", color="#222222")
    ax.text(-0.20, -1.16, "bits:", ha="right", va="center", fontsize=8.0, fontweight="bold", color=COL["oq"])
    for c, (k, bl) in enumerate(zip(union_keys, bits_lbl)):
        ec = COL["gw"] if k in strict_anc else COL["oq"]
        fc = "#DCEEFB" if k in strict_anc else "#FDE3D2"
        ax.add_patch(Rectangle((c, -0.74), 0.90, 0.58, fc=fc, ec=ec, lw=0.85))
        ax.text(c + 0.45, -0.45, f"k{k}", ha="center", va="center", fontsize=8.0, fontweight="bold", color="#222222")
        ax.add_patch(Rectangle((c, -1.46), 0.90, 0.58, fc="#FFF5EE", ec=COL["oq"], lw=0.75))
        ax.text(c + 0.45, -1.17, bl, ha="center", va="center", fontsize=8.0, color="#442200")

    ax.text(2.55, -2.02, "14/24 visible (58.3%); 6 keys visited once\nDFS Compact: [0,1] anc + [4..7] group",
            ha="center", va="center", fontsize=8.0, color="#333333", linespacing=1.24)

    save(fig, "fig1_ancestor_compaction.pdf")


# ---------------------------------------------------------------------------
# Figure 2: Bounded Bitmap Compaction GPU execution, GQA packing, and reuse
# ---------------------------------------------------------------------------
def make_fig2():
    fig = plt.figure(figsize=(FIG_W, 5.55))
    gs = fig.add_gridspec(2, 1, left=0.015, right=0.985, top=0.955, bottom=0.018,
                          hspace=0.14, height_ratios=[0.94, 1.28])

    def rbox(ax, x, y, w, h, fc, ec, lw=0.9, ls="-", r=0.11):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0.02,rounding_size={r}",
                                    fc=fc, ec=ec, lw=lw, ls=ls))

    def arr(ax, x0, y0, x1, y1, col="#444444", lw=1.0, ls="-"):
        ax.annotate("", xy=(x1, y1), xytext=(x0, y0),
                    arrowprops=dict(arrowstyle="-|>", color=col, lw=lw, ls=ls, mutation_scale=9.5))

    # ---- Panel (a): Stage 1 Metadata built once per candidate tree ----
    ax = fig.add_subplot(gs[0])
    ax.set_xlim(0, 10.0)
    ax.set_ylim(0, 4.35)
    ax.axis("off")
    ax.set_title("(a) Stage 1: Bitmap metadata (built once per tree, reused L layers)", pad=3, fontsize=8.6)

    rbox(ax, 0.10, 0.14, 9.80, 4.02, "#FFFAF6", COL["oq"], lw=0.9, ls="--")

    # Left: Candidate tree inputs
    rbox(ax, 0.26, 1.38, 1.98, 2.54, "#F1F3F5", "#666666", lw=0.85)
    ax.text(1.25, 3.60, "Tree inputs", ha="center", va="center", fontsize=8.1, fontweight="bold", color="#222222")
    ax.text(1.25, 2.40, "parents [B, N]\ndepths [B, N]\npreallocated\nworkspace",
            ha="center", va="center", fontsize=8.0, color="#333333", linespacing=1.28)

    # Center: Two single-launch GPU builder paths (conceptual, no low-level intrinsics)
    rbox(ax, 2.58, 2.74, 4.18, 1.18, "#FFFFFF", COL["oq"], lw=1.0)
    ax.text(4.67, 3.58, "DFS-ordered GPU builder", ha="center", va="center",
            fontsize=8.0, fontweight="bold", color=COL["oq"])
    ax.text(4.67, 3.08, "1 warp / group; atomic-free\nexact union via DFS bounds", ha="center", va="center",
            fontsize=7.9, color="#333333", linespacing=1.18)

    rbox(ax, 2.58, 1.38, 4.18, 1.18, "#FFFFFF", COL["dfs"], lw=1.0)
    ax.text(4.67, 2.22, "General-order GPU builder", ha="center", va="center",
            fontsize=8.0, fontweight="bold", color=COL["dfs"])
    ax.text(4.67, 1.72, "shared-memory hash table\nsupports arbitrary permutations", ha="center", va="center",
            fontsize=7.9, color="#333333", linespacing=1.18)

    # Right: Compacted metadata outputs
    rbox(ax, 7.10, 1.38, 2.64, 2.54, "#FEF1E7", COL["oq"], lw=1.0)
    ax.text(8.42, 3.60, "Compacted buffers", ha="center", va="center", fontsize=8.1, fontweight="bold", color="#8A3400")
    ax.text(8.42, 2.42, r"keys $U_t$ [B, G, C]" + "\n" + r"64-bit masks $b_t$" + "\n" + r"lengths $L_t$ [B, G]" + "\noverflow flag [1]",
            ha="center", va="center", fontsize=8.0, color="#222222", linespacing=1.28)

    arr(ax, 2.27, 3.12, 2.55, 3.32, COL["oq"])
    arr(ax, 2.27, 2.20, 2.55, 1.98, COL["dfs"])
    arr(ax, 6.79, 3.32, 7.07, 3.12, COL["oq"])
    arr(ax, 6.79, 1.98, 7.07, 2.20, COL["dfs"])

    # Bottom bar: Exact static-bound condition + layer reuse
    rbox(ax, 0.26, 0.24, 6.50, 0.96, "#EEF5FB", COL["gw"], lw=0.85)
    ax.text(3.51, 0.72, r"Static bound ($N \leq C$ or DFS $d_{\max}+B_q \leq C$): 0 sync" + "\nUnbounded dynamic tree: 4-byte D2H check",
            ha="center", va="center", fontsize=7.9, fontweight="bold", color="#004C78", linespacing=1.24)
    rbox(ax, 7.10, 0.24, 2.64, 0.96, "#EAF6F2", COL["dfs"], lw=0.85)
    ax.text(8.42, 0.72, "Reused across\nall L layers", ha="center", va="center",
            fontsize=8.0, fontweight="bold", color="#00664B", linespacing=1.22)
    arr(ax, 8.42, 1.35, 8.42, 1.23, COL["dfs"])

    # ---- Panel (b): Stage 2 Concrete 4-head GQA Bitmap Compaction program ----
    ax = fig.add_subplot(gs[1])
    ax.set_xlim(0, 10.0)
    ax.set_ylim(0, 5.75)
    ax.axis("off")
    ax.set_title(r"(b) Stage 2: Bitmap Compaction program $(b, h_g, g)$ (4-head GQA)", pad=3, fontsize=8.6)

    rbox(ax, 0.10, 0.14, 9.80, 5.42, "#F6FAFD", COL["gw"], lw=0.9, ls="--")

    # Left column: Concrete packed Q tile (4 query heads x 16 queries = 64 x D)
    rbox(ax, 0.26, 0.34, 2.08, 5.02, "#FFFFFF", COL["gw"], lw=0.85)
    ax.text(1.30, 5.06, "Packed Q tile", ha="center", va="center", fontsize=8.1, fontweight="bold", color=COL["gw"])
    ax.text(1.30, 4.66, r"$64 \times D$ ($G_h{=}4$)" + "\n1 shared KV head", ha="center", va="center",
            fontsize=7.9, color="#333333", linespacing=1.18)
    head_cols = ["#CFE6F7", "#AED6F1", "#CFE6F7", "#AED6F1"]
    for hi in range(4):
        y = 3.70 - hi * 0.64
        ax.add_patch(Rectangle((0.44, y), 1.72, 0.56, fc=head_cols[hi], ec=COL["gw"], lw=0.8))
        ax.text(1.30, y + 0.28, f"head h{hi} (16 q)", ha="center", va="center", fontsize=8.0, color="#003D61")
    ax.text(1.30, 1.08, "Grid:\n" + r"$(B, H_q/G_h, \lceil N/B_q\rceil)$", ha="center", va="center",
            fontsize=7.8, color="#444444", linespacing=1.24)

    # Center-left: Prefix loop
    rbox(ax, 2.58, 2.60, 2.14, 2.76, "#FFFFFF", "#555555", lw=0.9)
    ax.text(3.65, 5.06, "1. Shared prefix", ha="center", va="center", fontsize=8.1, fontweight="bold", color="#333333")
    ax.text(3.65, 4.74, "(optional fused)", ha="center", va="center", fontsize=7.8, color="#555555")
    ax.add_patch(Rectangle((2.78, 3.84), 0.78, 0.62, fc="#E4E7EB", ec="#555555", lw=0.75))
    ax.text(3.17, 4.15, r"$K_p^\top$", ha="center", va="center", fontsize=8.2, fontweight="bold")
    ax.add_patch(Rectangle((3.74, 3.84), 0.78, 0.62, fc="#E4E7EB", ec="#555555", lw=0.75))
    ax.text(4.13, 4.15, r"$V_p$", ha="center", va="center", fontsize=8.2, fontweight="bold")
    ax.text(3.65, 3.16, "Contiguous tiles\n" + r"across $P_b$ tokens", ha="center", va="center",
            fontsize=7.9, color="#333333", linespacing=1.24)

    # Center-right: Gathered ancestor tile + replicated visibility mask
    rbox(ax, 4.88, 2.60, 2.90, 2.76, "#FFF7F0", COL["oq"], lw=1.0)
    ax.text(6.33, 5.06, "2. Ancestor tiles", ha="center", va="center", fontsize=8.1, fontweight="bold", color=COL["oq"])
    ax.add_patch(Rectangle((5.16, 4.10), 1.06, 0.62, fc="#FDE3D2", ec=COL["oq"], lw=0.8))
    ax.text(5.69, 4.41, r"$K_t[U_t]^\top$", ha="center", va="center", fontsize=8.0, fontweight="bold")
    ax.add_patch(Rectangle((6.44, 4.10), 1.06, 0.62, fc="#FDE3D2", ec=COL["oq"], lw=0.8))
    ax.text(6.97, 4.41, r"$V_t[U_t]$", ha="center", va="center", fontsize=8.0, fontweight="bold")
    ax.text(6.33, 3.74, r"64-bit mask $b_t$ on $S$:", ha="center", va="center", fontsize=7.9, color="#442200")
    for hi in range(4):
        x = 5.18 + hi * 0.58
        ax.add_patch(Rectangle((x, 3.16), 0.54, 0.38, fc="#FCE0CE" if hi % 2 == 0 else "#F7C5A8", ec=COL["oq"], lw=0.65))
        ax.text(x + 0.27, 3.35, f"h{hi}", ha="center", va="center", fontsize=8.0, fontweight="bold", color="#662800")
    ax.text(6.33, 2.86, "16 bits × 4 = 64 bits", ha="center", va="center", fontsize=7.9, color="#662800")

    # Bottom-center: Shared FP32 Online-Softmax Accumulators
    rbox(ax, 2.58, 0.34, 5.20, 1.88, "#EAF6F2", COL["dfs"], lw=1.0)
    ax.text(5.18, 1.88, "Shared FP32 online softmax (m, l, acc)", ha="center", va="center",
            fontsize=8.1, fontweight="bold", color="#00664B")
    ax.text(5.18, 1.04, "Prefix and tree tiles update one state.\nNo cross-program partial reduction;\nsplit mode merges prefix LSE once.",
            ha="center", va="center", fontsize=7.9, color="#1D4D3E", linespacing=1.28)

    # Right: Output store
    rbox(ax, 8.00, 1.15, 1.74, 3.35, "#FFFFFF", COL["dfs"], lw=1.0)
    ax.text(8.87, 4.14, "Output O", ha="center", va="center", fontsize=8.1, fontweight="bold", color="#00664B")
    ax.add_patch(Rectangle((8.21, 2.72), 1.32, 0.92, fc="#D5EFE6", ec=COL["dfs"], lw=0.85))
    ax.text(8.87, 3.18, r"$O = \mathrm{acc}/l$", ha="center", va="center", fontsize=8.1, fontweight="bold", color="#004D38")
    ax.text(8.87, 1.92, "Direct store\nfor live\nquery rows", ha="center", va="center",
            fontsize=7.9, color="#333333", linespacing=1.26)

    arr(ax, 2.36, 4.15, 2.55, 4.15, COL["gw"])
    arr(ax, 4.74, 4.15, 4.86, 4.15, COL["oq"])
    arr(ax, 3.65, 2.57, 3.65, 2.26, COL["dfs"])
    arr(ax, 6.33, 2.57, 6.33, 2.26, COL["dfs"])
    arr(ax, 7.80, 0.85, 8.87, 0.85, COL["dfs"])
    arr(ax, 8.87, 0.85, 8.87, 1.12, COL["dfs"])

    save(fig, "fig2_gpu_execution.pdf")


# ---------------------------------------------------------------------------
# Figure 3: Certified generative retrieval (SIDECAR) workflow illustration
# ---------------------------------------------------------------------------
def make_fig3():
    fig, ax = plt.subplots(figsize=(FIG_W, 3.15))
    fig.subplots_adjust(left=0.01, right=0.99, top=0.90, bottom=0.02)
    ax.set_xlim(0, 10.0)
    ax.set_ylim(0, 4.85)
    ax.axis("off")
    ax.set_title("Certified generative retrieval pipeline (SIDECAR, 4-level semantic IDs)", pad=3, fontsize=8.7)

    def box(x, y, w, h, title, body, fc, ec, tcol="#222222", lw=0.95):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.03,rounding_size=0.14",
                                    fc=fc, ec=ec, lw=lw))
        ax.text(x + w / 2, y + h - 0.34, title, ha="center", va="center", fontsize=8.1, fontweight="bold", color=tcol)
        ax.text(x + w / 2, y + (h - 0.50) / 2, body, ha="center", va="center", fontsize=8.0, color="#222222", linespacing=1.22)

    def arr(x0, y0, x1, y1, col="#444444", lw=1.05, ls="-", rad=0.0):
        cs = f"arc3,rad={rad}" if rad != 0.0 else "arc3,rad=0"
        ax.annotate("", xy=(x1, y1), xytext=(x0, y0),
                    arrowprops=dict(arrowstyle="-|>", color=col, lw=lw, ls=ls, mutation_scale=9.5, connectionstyle=cs))

    # Top row: 1 -> 2 -> 3 (QAttention) -> 4 (Certify)
    box(0.12, 2.54, 2.08, 2.08, "1. User + Draft", "History prefix\n(P = 64 tokens)\n+ 500 cached\ncandidate IDs", "#F2F4F7", "#555555")
    box(2.50, 2.54, 2.26, 2.08, "2. Draft Skeleton", "4-level ID trie;\nprune 1-item tails;\nseed-1 means:\n326 & 358 nodes", "#EEF5FB", COL["gw"], COL["gw"])
    box(5.06, 2.54, 2.38, 2.08, "3. Pass-1 Scoring", "QAttention (4L FP32)\nscores skeleton &\nsaves pass-1 KV\n(accelerated stage)", "#FFF4EC", COL["oq"], COL["oq"], lw=1.35)
    box(7.74, 2.54, 2.14, 2.08, "4. Certify", "Compare 10th\nbest " + r"$s_{10}$" + "\nvs. unvisited\nbound $U$", "#EAF6F2", COL["dfs"], COL["dfs"])

    arr(2.23, 3.58, 2.47, 3.58)
    arr(4.79, 3.58, 5.03, 3.58)
    arr(7.47, 3.58, 7.71, 3.58)

    # Bottom row: Uncertified beam (left) | Shared Fallback (middle) | Pass-1 Certified (right)
    ax.add_patch(FancyBboxPatch((0.12, 0.16), 4.24, 1.56, boxstyle="round,pad=0.03,rounding_size=0.12",
                                fc="#FAFAFA", ec="#BBBBBB", ls="--", lw=0.85))
    ax.text(2.24, 0.94, "Uncertified beam (W = 64–256):\nskips certification and fallback;\nfaster when guarantees unneeded.",
            ha="center", va="center", fontsize=7.9, color="#444444", linespacing=1.26)

    box(4.66, 0.16, 2.78, 1.56, "Fallback (76.2%)", r"$s_{10} < U$: shared masked" + "\nSDPA + cached KV\nexpands open branches", "#FDECEC", COL["pt_meta"], COL["pt_meta"])
    box(7.74, 0.16, 2.14, 1.56, "Pass-1 (23.8%)", r"$s_{10} \geq U$: return" + "\ncertified top-10\nimmediately", "#E3F6EE", COL["dfs"], "#00664B")

    # Cached KV transfer (dashed, one-way from Pass-1 Scoring to Fallback)
    arr(5.85, 2.51, 5.85, 1.75, "#777777", lw=0.95, ls="--")
    ax.text(5.76, 2.13, "cached\nKV", ha="right", va="center", fontsize=7.6, color="#555555", linespacing=1.08)

    # Certify -> Pass-1 Certified (green, straight down)
    arr(8.81, 2.51, 8.81, 1.75, COL["dfs"], lw=1.1)

    # Certify <-> Fallback loop (strictly between Certify and Fallback, NOT Pass-1 Scoring!)
    arr(8.18, 2.51, 6.82, 1.75, COL["pt_meta"], lw=1.05, rad=0.12)
    arr(7.24, 1.75, 8.50, 2.51, COL["pt_meta"], lw=1.05, rad=0.15)
    ax.text(7.72, 2.02, "re-certify", ha="center", va="center", fontsize=7.6, color=COL["pt_meta"],
            bbox=dict(boxstyle="round,pad=0.06", fc="white", ec="none", alpha=0.92))

    save(fig, "fig3_sidecar_pipeline.pdf")


# ---------------------------------------------------------------------------
# Figure 4: Certified generative retrieval results (Beauty & Sports split + Beam/H100)
# ---------------------------------------------------------------------------
def make_fig4():
    rec = load_json("reconciled/reconciled_metrics.json")
    p5 = load_json("journal_v2/p5_sidecar_confirm.json")
    h0 = load_json("journal_v2/h100_v2_session0.json")
    h1 = load_json("journal_v2/h100_v2_session1.json")

    fig = plt.figure(figsize=(FIG_W, 5.15))
    gs = fig.add_gridspec(2, 2, left=0.13, right=0.98, top=0.935, bottom=0.088,
                          hspace=0.38, wspace=0.14, height_ratios=[1.0, 1.12])

    recs = {(r["ckpt"], r["boundary"], r["B"], r["cand"]): r for r in rec["item4_sidecar_sampling_hierarchy"]["records"]}
    bs = [1, 4, 16, 64]
    bx = np.arange(len(bs))

    panels = [
        (gs[0, 0], "(a) Amazon Beauty (Ada)",
         [("beauty_seed1", "Seed 1", COL["gw"], "o", "-"),
          ("beauty_seed2", "Seed 2*", COL["gw_split"], "s", "--"),
          ("beauty_seed3", "Seed 3", "#1B4F72", "^", "-.")]),
        (gs[0, 1], "(b) Amazon Sports (Ada)",
         [("sports_seed1", "Seed 1", COL["oq"], "o", "-"),
          ("sports_seed2", "Seed 2", COL["spancast"], "s", "--"),
          ("sports_seed3", "Seed 3", "#8E3500", "^", "-.")]),
    ]

    for idx, (slot, title, seeds) in enumerate(panels):
        ax = fig.add_subplot(slot)
        ax.axhline(1.0, color="#333333", ls="--", lw=0.85, zorder=1)
        for si, (ck, lbl, col, mk, ls) in enumerate(seeds):
            dx = (si - 1) * 0.14
            ys, lo, hi = [], [], []
            for b in bs:
                r = recs[(ck, "online", b, "ours_gw_fused_v3")]
                ys.append(r["twoway_gmean"])
                lo.append(r["twoway_gmean"] - r["twoway_ci95"][0])
                hi.append(r["twoway_ci95"][1] - r["twoway_gmean"])
            ax.errorbar(bx + dx, ys, yerr=[lo, hi], fmt=f"{mk}{ls}", color=col,
                        ms=4.3, lw=1.15, capsize=2.2, label=lbl, zorder=3)
        ax.set_xticks(bx)
        ax.set_xticklabels([f"B={b}" for b in bs])
        ax.set_ylim(0.78, 1.30)
        ax.set_title(title, pad=4, fontsize=8.8)
        if idx == 0:
            ax.set_ylabel("Speedup over baseline\n(two-way GM, >1 favors GW)")
        else:
            ax.tick_params(labelleft=False)
        ax.legend(loc="lower right", frameon=True, framealpha=0.95, edgecolor="#CCCCCC", handletextpad=0.35, fontsize=7.9)

    axc = fig.add_subplot(gs[1, :])
    groups = ["RTX 4000 Ada\n(Beauty s1)", "H100 Alloc. 0\n(Beauty s1)", "H100 Alloc. 1\n(Beauty s1)"]
    gx = np.arange(len(groups))
    ada_b = p5["cells"]["beauty_seed1:online:B64"]["backends"]
    s0_b = h0["sidecar_v3"]["datasets"]["beauty_seed1"]["64"]["backends"]
    s1_b = h1["sidecar_v3"]["datasets"]["beauty_seed1"]["64"]["backends"]

    series = [
        ("Beam W=64 (uncert.)", COL["beam64"], "///",
         [ada_b["beam_triton_fused_graph_W64"]["median"], s0_b["beam_triton_fused_graph_W64"]["median_ms"], s1_b["beam_triton_fused_graph_W64"]["median_ms"]]),
        ("Beam W=256 (uncert.)", COL["beam256"], "///",
         [ada_b["beam_triton_fused_graph_W256"]["median"], s0_b["beam_triton_fused_graph_W256"]["median_ms"], s1_b["beam_triton_fused_graph_W256"]["median_ms"]]),
        ("Grouped Walk (cert.)", COL["gw"], None,
         [ada_b["ours_gw_fused_v3"]["median"], s0_b["ours_gw_fused_v3"]["median_ms"], s1_b["ours_gw_fused_v3"]["median_ms"]]),
        ("Bitmap (cert.)", COL["oq"], None,
         [ada_b["ours_orig_qattn_fused_v3"]["median"], s0_b["ours_orig_qattn_fused_v3"]["median_ms"], s1_b["ours_orig_qattn_fused_v3"]["median_ms"]]),
        ("FlexAttention (cert.)", COL["flex"], None,
         [ada_b["rel_flex"]["median"], s0_b["rel_flex"]["median_ms"], s1_b["rel_flex"]["median_ms"]]),
    ]
    offsets = [-0.36, -0.20, 0.01, 0.175, 0.34]
    bw = 0.142
    for si, ((slbl, scol, hatch, svals), off) in enumerate(zip(series, offsets)):
        bars = axc.bar(gx + off, svals, bw, color=scol, label=slbl,
                       hatch=hatch, edgecolor="#FFFFFF" if hatch else "none", lw=0.4)
        for bar, v in zip(bars, svals):
            axc.text(bar.get_x() + bar.get_width() / 2, v + 0.55, f"{v:.1f}",
                     ha="center", va="bottom", fontsize=7.6, color="#222222")

    axc.set_xticks(gx)
    axc.set_xticklabels(groups)
    axc.set_ylim(0, 50.0)
    axc.set_ylabel("Online B=64 latency (ms)")
    axc.set_title("(c) Batch-64 certified FP32 vs. uncertified beam search", pad=4, fontsize=8.8)
    axc.legend(loc="upper right", ncol=2, frameon=True, framealpha=0.96, edgecolor="#CCCCCC",
               columnspacing=0.75, handletextpad=0.35, fontsize=7.8)

    save(fig, "fig4_certified_retrieval.pdf")


# ---------------------------------------------------------------------------
# Figure 5: SmolLM3-3B speculative decoding — attention, fixed step, closed-loop
# ---------------------------------------------------------------------------
def make_fig5():
    c3 = load_json("final_confirmation/exp_c3_smollm3_repeatability.json")

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(FIG_W, 5.00), gridspec_kw={"height_ratios": [1.16, 1.02]})
    fig.subplots_adjust(left=0.19, right=0.97, top=0.935, bottom=0.095, hspace=0.58)

    refs = ["vs. SDPA\n(attn: 5.78×)", "vs. Spancast\n(attn: 2.34×)", "vs. Grouped Walk\n(attn: 1.48×)"]
    rx = np.arange(3)
    cl_keys = ["orig_qattn_over_rel_sdpa_cuda_mask_tps", "orig_qattn_over_rel_spancast_cuda_mask_tps", "orig_qattn_over_ours_gw_fused_v3_tps"]
    div_keys = ["orig_qattn_vs_rel_sdpa_cuda_mask", "orig_qattn_vs_rel_spancast_cuda_mask", "orig_qattn_vs_ours_gw_fused_v3"]
    rep_keys = ["rel_sdpa_cuda_mask_over_orig_qattn_prep_plus_verify_ms",
                "rel_spancast_cuda_mask_over_orig_qattn_prep_plus_verify_ms",
                "ours_gw_fused_v3_over_orig_qattn_prep_plus_verify_ms"]

    rp_pt = [c3["fixed_trajectory_replay"]["paired_prompt_clustered_ci"][k]["point"] for k in rep_keys]
    rp_lo = [c3["fixed_trajectory_replay"]["paired_prompt_clustered_ci"][k]["point"] - c3["fixed_trajectory_replay"]["paired_prompt_clustered_ci"][k]["ci95_lo"] for k in rep_keys]
    rp_hi = [c3["fixed_trajectory_replay"]["paired_prompt_clustered_ci"][k]["ci95_hi"] - c3["fixed_trajectory_replay"]["paired_prompt_clustered_ci"][k]["point"] for k in rep_keys]

    same_pt = [c3["closed_loop_exact_divergence"][k]["same_trajectory_tps_gmean"] for k in div_keys]

    cl_pt = [c3["closed_loop_paired_twoway_ci"][k]["point"] for k in cl_keys]
    cl_lo = [c3["closed_loop_paired_twoway_ci"][k]["point"] - c3["closed_loop_paired_twoway_ci"][k]["twoway_ci95_lo"] for k in cl_keys]
    cl_hi = [c3["closed_loop_paired_twoway_ci"][k]["twoway_ci95_hi"] - c3["closed_loop_paired_twoway_ci"][k]["point"] for k in cl_keys]

    w = 0.25
    b1 = ax1.bar(rx - w, rp_pt, w, yerr=[rp_lo, rp_hi], capsize=2.2, color=COL["gw"], error_kw={"lw": 0.9}, label="Fixed replay (prep + verify)")
    b2 = ax1.bar(rx, same_pt, w, color=COL["spancast"], hatch="///", edgecolor="#FFFFFF", lw=0.4, label="Identical-trajectory subset")
    b3 = ax1.bar(rx + w, cl_pt, w, yerr=[cl_lo, cl_hi], capsize=2.2, color=COL["oq"], error_kw={"lw": 0.9}, label="Closed-loop (3 sessions × 60)")
    ax1.axhline(1.0, color="#333333", ls="--", lw=0.85)

    for bars, errs in [(b1, rp_hi), (b2, [0, 0, 0]), (b3, cl_hi)]:
        for bar, e in zip(bars, errs):
            h = bar.get_height()
            ax1.text(bar.get_x() + bar.get_width() / 2, h + e + 0.005, f"{h:.2f}×",
                     ha="center", va="bottom", fontsize=7.8, color="#222222")

    ax1.set_xticks(rx)
    ax1.set_xticklabels(refs)
    ax1.set_ylim(0.95, 1.26)
    ax1.set_ylabel("Speedup of Bitmap (>1)")
    ax1.set_title("(a) Attention vs. step & closed-loop speedup (N = 96)", pad=4, fontsize=8.8)
    ax1.legend(loc="upper right", frameon=True, framealpha=0.95, edgecolor="#CCCCCC", fontsize=7.8)

    bks = ["rel_sdpa_cuda_mask", "rel_spancast_cuda_mask", "ours_gw_fused_v3", "ours_orig_qattn_fused_v3"]
    blbls = ["SDPA", "Spancast", "Grouped Walk", "Bitmap"]
    bcols = [COL["sdpa"], COL["spancast"], COL["gw"], COL["oq"]]

    tot_ms = [c3["fixed_trajectory_replay"]["summary"][b]["prep_plus_verify_ms"]["median"] for b in bks]
    att_ms = [c3["fixed_trajectory_replay"]["summary"][b]["attn_36L_ms"]["median"] for b in bks]
    other_ms = [t - a for t, a in zip(tot_ms, att_ms)]

    by = np.arange(len(bks))[::-1]
    ax2.barh(by, other_ms, height=0.56, color="#D8DDE3", edgecolor="#9AA3AD", lw=0.6, label="Non-attention model + prep")
    ax2.barh(by, att_ms, left=other_ms, height=0.56, color=bcols, edgecolor="#FFFFFF", lw=0.5, label="36-layer tree attention")
    for y, t, a in zip(by, tot_ms, att_ms):
        pct = 100.0 * a / t
        ax2.text(t + 0.45, y, f"{t:.1f} ms ({a:.2f} ms, {pct:.1f}%)",
                 va="center", ha="left", fontsize=8.0, color="#222222")

    ax2.set_yticks(by)
    ax2.set_yticklabels(blbls)
    ax2.set_xlim(0, 48.0)
    ax2.set_ylim(-0.6, 3.65)
    ax2.set_xlabel("Median fixed-replay verification step latency (ms)")
    ax2.set_title("(b) Step-time breakdown explains the Amdahl ceiling", pad=22, fontsize=8.8)
    ax2.legend(loc="upper center", bbox_to_anchor=(0.48, 1.22), ncol=2, frameon=False, fontsize=7.9, columnspacing=1.0)

    save(fig, "fig5_speculative_decoding.pdf")


# ---------------------------------------------------------------------------
# Figure 6: Independent 180-tree speculative crossover (RTX 4000 Ada)
# ---------------------------------------------------------------------------
def make_fig6():
    c1 = load_json("final_confirmation/exp_c1_crossover_and_multilayer.json")
    fig, ax = plt.subplots(figsize=(FIG_W, 3.05))
    fig.subplots_adjust(left=0.145, right=0.97, top=0.89, bottom=0.18)

    ax.axhspan(1.0, 1.37, color="#FFF3EA", alpha=0.55, zorder=0)
    ax.axhspan(0.87, 1.0, color="#EEF6FC", alpha=0.60, zorder=0)
    ax.axhline(1.0, color="#333333", ls="--", lw=0.95, zorder=2)

    budgets = [32, 64, 96, 128, 192]
    markers = {1: "o", 2: "s", 4: "^"}
    b_cols = {1: COL["gw_split"], 2: COL["gw"], 4: COL["oq"]}
    offsets = {1: -3.2, 2: 0.0, 4: 3.2}
    for B in (1, 2, 4):
        xs, ys, lo_e, hi_e = [], [], [], []
        for N in budgets:
            st = c1["crossover_replication"][f"B{B}_N{N}"]["paired_speedups_derived_scope2"]["gw_fused_v3_over_orig_qattn_fused_v3"]
            xs.append(N + offsets[B])
            ys.append(st["point"])
            lo_e.append(st["point"] - st["twoway_ci95_lo"])
            hi_e.append(st["twoway_ci95_hi"] - st["point"])
        ax.errorbar(xs, ys, yerr=[lo_e, hi_e], fmt=f"{markers[B]}-", color=b_cols[B],
                    capsize=2.6, lw=1.4, ms=5.0, label=f"B = {B}", zorder=4)

    ax.text(24, 1.325, "Bitmap Compaction faster (>1): 213/216 at BN ≥ 256",
            fontsize=8.0, ha="left", va="center", color="#9A3F00", fontweight="bold")
    ax.text(197, 0.900, "Grouped Walk faster (<1): 237/252 at BN ≤ 128",
            fontsize=8.0, ha="right", va="center", color="#004C78", fontweight="bold")

    ax.set_xticks(budgets)
    ax.set_xticklabels([str(n) for n in budgets])
    ax.set_xlim(20, 204)
    ax.set_ylim(0.87, 1.37)
    ax.set_xlabel("Target tree budget N (36 held-out prompts per budget)")
    ax.set_ylabel("Speedup of Bitmap over GW\n(T_GW / T_Bitmap)")
    ax.set_title("Independent 180-tree crossover (Ada, P = 512, L = 36)", pad=5, fontsize=8.8)
    ax.legend(loc="center right", bbox_to_anchor=(0.985, 0.56), ncol=1, frameon=True,
              framealpha=0.95, edgecolor="#CCCCCC", fontsize=8.0)
    save(fig, "fig6_crossover.pdf")


# ---------------------------------------------------------------------------
# Figure 7: Causal ablations — STANDARDIZED speedup S = T_ref / T_tested (>1 favors tested)
# ---------------------------------------------------------------------------
def make_fig7():
    c2 = load_json("final_confirmation/exp_c2_causal_interactions.json")
    cfgs = ["sidecar_B64_L4", "spec_N32_B4_L36", "spec_N96_B4_L36", "spec_N192_B4_L36", "skew_d24_GQA8_L32"]
    lbls = ["Retrieval\nB=64", "Spec.\nN=32", "Spec.\nN=96", "Spec.\nN=192", "Skewed\nd=24"]

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(FIG_W, 5.20), gridspec_kw={"height_ratios": [1.06, 1.28]})
    fig.subplots_adjust(left=0.28, right=0.97, top=0.895, bottom=0.09, hspace=0.42)

    x = np.arange(len(cfgs))
    w = 0.34
    sp_cuda, sp_pt, revs = [], [], []
    for k in cfgs:
        pt = c2["configs"][k]["pytorch_meta_substitution_test"]
        g = pt["gw_direct_us"]
        sp_cuda.append(g / pt["oq_direct_cuda_us"])
        sp_pt.append(g / pt["oq_substituted_pytorch_meta_us"])
        revs.append(bool(pt["ranking_reversed_by_pytorch_meta"]))

    ax1.bar(x - w / 2, sp_cuda, w, color=COL["oq"], label="Bitmap (CUDA metadata)")
    ax1.bar(x + w / 2, sp_pt, w, color=COL["pt_meta"], hatch="///", edgecolor="#FFFFFF", lw=0.45,
            label="Bitmap (PyTorch metadata)")
    ax1.axhline(1.0, color="#333333", ls="--", lw=0.9)

    for i, (vc, vp, rev) in enumerate(zip(sp_cuda, sp_pt, revs)):
        ax1.text(i - w / 2, vc + 0.04, f"{vc:.2f}×", ha="center", va="bottom", fontsize=7.7, color="#7A2E00",
                 bbox=dict(boxstyle="round,pad=0.05", fc="white", ec="none", alpha=0.88), zorder=4)
        ax1.text(i + w / 2, vp + 0.04, f"{vp:.2f}×", ha="center", va="bottom", fontsize=7.7, color=COL["pt_meta"],
                 bbox=dict(boxstyle="round,pad=0.05", fc="white", ec="none", alpha=0.88), zorder=4)
        if rev:
            ax1.annotate("Winner\nflip", xy=(i + w / 2, vp + 0.24), xytext=(i + 0.14, 1.80),
                         ha="center", va="center", fontsize=7.9, fontweight="bold", color=COL["pt_meta"],
                         arrowprops=dict(arrowstyle="->", color=COL["pt_meta"], lw=0.95))

    ax1.set_xticks(x)
    ax1.set_xticklabels(lbls)
    ax1.set_ylim(0, 2.15)
    ax1.set_ylabel("Speedup over GW\n(T_GW / T_Bitmap)")
    ax1.set_title("(a) Metadata builder flips winner (>1 favors Bitmap)", pad=22, fontsize=8.8)
    ax1.legend(loc="upper center", bbox_to_anchor=(0.48, 1.18), ncol=2, frameon=False, fontsize=7.9, columnspacing=1.0)

    inter_defs = [
        ("compaction_fused_gqa_on", "Compaction (fused)"),
        ("fusion_oq_comp1_gqa_on", "Prefix fusion (Bitmap)"),
        ("fusion_dfs_gqa_on", "Prefix fusion (DFS)"),
        ("gqa_oq_comp1_fused", "GQA packing (fused)"),
        ("gqa_oq_comp1_split", "GQA packing (split)"),
        ("gw_vs_oq_matched_fused", "Bitmap vs. GW (fused)"),
        ("gw_vs_oq_matched_split", "Bitmap vs. GW (split)"),
    ]
    sel_cfgs = [("sidecar_B64_L4", "Retr. B64", "o"), ("spec_N32_B4_L36", "Spec N=32", "s"),
                ("spec_N96_B4_L36", "Spec N=96", "^"), ("spec_N192_B4_L36", "Spec N=192", "D"),
                ("skew_d24_GQA8_L32", "Skew d=24", "P")]
    sc_cols = [COL["beam64"], COL["sdpa"], COL["gw"], COL["oq"], COL["dfs"]]
    y_pos = np.arange(len(inter_defs))[::-1]
    ax2.axvline(1.0, color="#333333", ls="--", lw=0.85)
    for ci, (cfg, clbl, mk) in enumerate(sel_cfgs):
        dy = (ci - 2) * 0.14
        ys, xs, lo, hi = [], [], [], []
        for idx, (ikey, _) in enumerate(inter_defs):
            iv = c2["configs"][cfg]["direct_multilayer_interactions"][ikey]
            if iv is None:
                continue
            ys.append(y_pos[idx] + dy)
            xs.append(iv["median"])
            lo.append(iv["median"] - iv["min"])
            hi.append(iv["max"] - iv["median"])
        ax2.errorbar(xs, ys, xerr=[lo, hi], fmt=mk, color=sc_cols[ci], ms=4.5, lw=1.0, capsize=2.0, label=clbl)

    ax2.set_yticks(y_pos)
    ax2.set_yticklabels([d[1] for d in inter_defs], fontsize=8.0)
    ax2.set_xscale("log")
    ax2.xaxis.set_minor_formatter(NullFormatter())
    ax2.set_xticks([0.8, 1.0, 1.3, 1.8, 2.5, 4.5])
    ax2.set_xticklabels(["0.8×", "1.0×", "1.3×", "1.8×", "2.5×", "4.5×"])
    ax2.set_xlim(0.75, 5.15)
    ax2.set_xlabel("Direct L-layer speedup S = T_ref / T_tested (>1 favors feature)")
    ax2.set_title("(b) Isolated factor speedups (5-session [min, max])", pad=4, fontsize=8.8)
    ax2.legend(loc="lower right", frameon=True, framealpha=0.95, edgecolor="#CCCCCC",
               ncol=2, handletextpad=0.3, columnspacing=0.7, fontsize=7.8)

    save(fig, "fig7_causal_ablations.pdf")


# ---------------------------------------------------------------------------
# Figure 8: Constant-B=4 scaling sweeps WITH compact winner strips
# ---------------------------------------------------------------------------
def make_fig8():
    r2 = load_json("r2_controls/r2_local_controls.json")
    p2 = load_json("journal_v2/p2_controlled_sweeps.json")
    ts_rows = sorted(r2["tree_size_N_constB4"], key=lambda r: int(r["N"]))
    dp_rows = sorted([r for r in p2["rows"] if r["sweep"] == "depth"], key=lambda r: int(r["label"].split("=")[1]))
    pr_rows = sorted(r2["prefix_len_constB4"], key=lambda r: int(r["P"]))

    winner_meta = {
        "rel_sdpa_cuda_mask": ("SD", COL["sdpa"], "white"),
        "gw_fused_v3": ("GW", COL["gw"], "white"),
        "gw_split_v3": ("GWs", COL["gw_split"], "#111111"),
        "dfs_fused_v3": ("DFS", COL["dfs"], "white"),
        "orig_qattn_fused_v3": ("Bit", COL["oq"], "white"),
        "rel_spancast_cuda_mask": ("Sp", COL["spancast"], "#111111"),
    }

    fig = plt.figure(figsize=(FIG_W, 6.20))
    outer = fig.add_gridspec(3, 1, left=0.145, right=0.97, top=0.885, bottom=0.068, hspace=0.47)

    def make_panel(slot, rows, x_fn, xlabel, title, xticks, xticklabels, include_gw_split=False, spancast_pt=None, extra_fn=None):
        sub = slot.subgridspec(2, 1, height_ratios=[3.8, 0.95], hspace=0.06)
        ax = fig.add_subplot(sub[0])
        axw = fig.add_subplot(sub[1])

        xs = np.array([x_fn(r) for r in rows], dtype=float)
        series = [
            ("gw_fused_v3", COL["gw"], "GW (fused)", "-", "o"),
            ("dfs_fused_v3", COL["dfs"], "DFS", "-.", "p"),
            ("orig_qattn_fused_v3", COL["oq"], "Bitmap", "-", "s"),
            ("rel_sdpa_cuda_mask", COL["sdpa"], "SDPA", ":", "x"),
        ]
        if include_gw_split:
            series.insert(1, ("gw_split_v3", COL["gw_split"], "GW (split)", "--", "v"))

        for bk, col, lbl, ls, mk in series:
            ys = np.array([r["results"][bk]["scope2_L_total_us"] / 1000.0 if bk in r["results"] else np.nan for r in rows], dtype=float)
            ax.plot(xs, ys, ls=ls, marker=mk, ms=3.6, lw=1.25, color=col, label=lbl)
        if spancast_pt is not None:
            ax.scatter([spancast_pt[0]], [spancast_pt[1]], marker="*", s=82, color=COL["spancast"],
                       edgecolors="#664400", linewidths=0.5, zorder=5, label="Spancast")

        ax.set_xscale("log", base=2)
        ax.set_yscale("log")
        ax.set_xticks(xticks)
        ax.set_xticklabels([])
        ax.set_ylabel("Latency (ms)")
        ax.set_title(title, pad=4, fontsize=8.8)
        if extra_fn:
            extra_fn(ax)

        axw.set_xscale("log", base=2)
        axw.set_xlim(ax.get_xlim())
        axw.set_ylim(0, 1)
        axw.set_yticks([])
        axw.set_ylabel("Best", rotation=0, labelpad=14, va="center", fontsize=8.0, fontweight="bold", color="#333333")
        for sp in ("top", "right", "left"):
            axw.spines[sp].set_visible(False)
        axw.grid(False)

        logx = np.log2(xs)
        for i, r in enumerate(rows):
            elig = {bk: v["scope2_L_total_us"] for bk, v in r["results"].items()
                    if isinstance(v, dict) and v.get("scope2_L_total_us") is not None}
            win = min(elig, key=elig.get)
            code, wcol, tcol = winner_meta[win]
            if len(logx) > 1:
                dl = (logx[i] - logx[i - 1]) * 0.44 if i > 0 else (logx[1] - logx[0]) * 0.44
                dr = (logx[i + 1] - logx[i]) * 0.44 if i < len(logx) - 1 else (logx[-1] - logx[-2]) * 0.44
                hw = min(dl, dr, 0.44)
            else:
                hw = 0.35
            x0, x1 = 2.0 ** (logx[i] - hw), 2.0 ** (logx[i] + hw)
            axw.add_patch(Rectangle((x0, 0.08), x1 - x0, 0.84, fc=wcol, ec="#FFFFFF", lw=0.6))
            axw.text(xs[i], 0.50, code, ha="center", va="center", fontsize=7.6, fontweight="bold", color=tcol)

        axw.set_xticks(xticks)
        axw.set_xticklabels(xticklabels, fontsize=8.1)
        axw.set_xlabel(xlabel, labelpad=2)
        return ax

    def extra_n(ax):
        ax.axvspan(12, 165, color="#ECECEC", alpha=0.80, zorder=0)
        ax.text(44, 20.0, "SDPA wins (N ≤ 128)", fontsize=8.0, ha="center", color="#333333")

    def extra_d(ax):
        ax.axvline(112, color=COL["oq"], ls="--", lw=0.9, alpha=0.8)
        ax.text(165, 27.0, "Bitmap cap\nC=128 overflow", fontsize=7.8, ha="center", va="center", color="#8A3400",
                bbox=dict(boxstyle="round,pad=0.16", fc="white", ec="none", alpha=0.92))

    def extra_p(ax):
        ax.annotate("GW leads\nat P=32K", xy=(32768, 244.1), xytext=(12000, 12.0),
                    ha="center", va="center", fontsize=8.0, fontweight="bold", color=COL["gw"],
                    arrowprops=dict(arrowstyle="->", color=COL["gw"], lw=0.95, connectionstyle="arc3,rad=0.18"))

    ax_a = make_panel(outer[0], ts_rows, lambda r: int(r["N"]),
                      "Tree size N (log2)", "(a) Tree size at constant B=4 (P=64, D=32, FP32, L=4)",
                      [16, 64, 256, 1024, 4096, 8192], ["16", "64", "256", "1K", "4K", "8K"],
                      include_gw_split=True, extra_fn=extra_n)

    sp_d255 = next(r["results"]["rel_spancast_cuda_mask"]["scope2_L_total_us"] / 1000.0 for r in dp_rows if r["label"] == "d=255")
    make_panel(outer[1], dp_rows, lambda r: int(r["label"].split("=")[1]),
               "Max depth d (log2; d=255 is 256-node chain)", "(b) Depth at constant B=4 (N=256, P=256, D=128, L=36)",
               [2, 8, 32, 64, 128, 255], ["2", "8", "32", "64", "128", "255"],
               include_gw_split=False, spancast_pt=(255, sp_d255), extra_fn=extra_d)

    make_panel(outer[2], pr_rows, lambda r: max(16, int(r["P"])),
               "Prefix length P (* denotes P=0)", "(c) Prefix length at constant B=4 (N=192, D=128, L=36)",
               [16, 128, 1024, 8192, 32768], ["0*", "128", "1K", "8K", "32K"],
               include_gw_split=True, extra_fn=extra_p)

    handles, labels = ax_a.get_legend_handles_labels()
    handles.append(Line2D([0], [0], marker="*", color="none", markerfacecolor=COL["spancast"],
                          markeredgecolor="#664400", ms=7.5, label="Spancast"))
    labels.append("Spancast")
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.54, 0.996), ncol=3,
               frameon=False, columnspacing=1.1, handletextpad=0.35, fontsize=8.0)
    save(fig, "fig8_scaling_regimes.pdf")


# ---------------------------------------------------------------------------
# Figure 9: Specialized baselines — Panel A normalized latency heatmap + Panel B dot-interval
# ---------------------------------------------------------------------------
def make_fig9():
    sp = load_json("specialized_r4/specialized_r4_results.json")
    a36 = sp["attention_36l_p512"]
    ver = sp["smollm3_full_model_verification"]

    fig = plt.figure(figsize=(FIG_W, 5.85))
    # Explicit manual layout so heatmap colorbar has generous right margin while Panel (b) spans cleanly
    ax1 = fig.add_axes([0.25, 0.565, 0.59, 0.365])
    cax = fig.add_axes([0.855, 0.565, 0.025, 0.365])
    ax2 = fig.add_axes([0.25, 0.080, 0.72, 0.385])

    cfgs = ["N32_code", "N96_code", "N192_code", "B4_N32_het", "B4_N96_het", "B4_N192_het"]
    clbls = ["B1\nN=32", "B1\nN=96", "B1\nN=192", "B4\nN=32", "B4\nN=96", "B4\nN=192"]
    row_bks = [
        ("ours_gw_fused_v3", "Grouped Walk"),
        ("ours_dfs_fused_v3", "DFS Compact"),
        ("ours_orig_qattn_fused_v3", "Bitmap Comp."),
        ("flashmask_fa2_native_gpu_prep", "FM-Nat (GPU)"),
        ("flashmask_fa2_native_cpu_prep", "FM-Nat (CPU)"),
        ("rel_spancast_cuda_mask", "Spancast"),
        ("fasttree_split", "FastTree"),
        ("binflash_split_gqa", "BinFlash"),
        ("rel_sdpa_cuda_mask", "SDPA"),
    ]
    mat_ms = np.zeros((len(row_bks), len(cfgs)), dtype=float)
    for r, (bk, _) in enumerate(row_bks):
        for c, cfg in enumerate(cfgs):
            mat_ms[r, c] = a36[cfg]["backends"][bk]["total_36l_host_us_med"] / 1000.0

    col_min = mat_ms.min(axis=0, keepdims=True)
    norm = mat_ms / col_min

    cmap = LinearSegmentedColormap.from_list("rel_slowdown", ["#E3F5EC", "#FFF6D6", "#F7B674", "#D55E00"])
    vis_val = np.clip(np.log2(norm), 0.0, 2.2)
    im = ax1.imshow(vis_val, aspect="auto", cmap=cmap, vmin=0.0, vmax=2.2)
    ax1.grid(False)
    ax1.axhline(2.5, color="#333333", lw=1.1, ls="-")

    for r in range(len(row_bks)):
        for c in range(len(cfgs)):
            val = mat_ms[r, c]
            is_best = (r == int(np.argmin(mat_ms[:, c])))
            txt = f"{val:.2f}" if val < 10.0 else f"{val:.1f}"
            tcol = "white" if vis_val[r, c] > 1.55 else "#1A1A1A"
            ax1.text(c, r, txt, ha="center", va="center", fontsize=8.0,
                     fontweight="bold" if is_best else "normal", color=tcol)
            if is_best:
                ax1.add_patch(Rectangle((c - 0.48, r - 0.46), 0.96, 0.92,
                                        fill=False, edgecolor="#004C78", lw=1.6, zorder=4))

    ax1.set_xticks(np.arange(len(cfgs)))
    ax1.set_xticklabels(clbls, fontsize=8.0)
    ax1.set_yticks(np.arange(len(row_bks)))
    ax1.set_yticklabels([lbl for _, lbl in row_bks], fontsize=8.1)
    ax1.tick_params(length=0, pad=3)
    for sp_name in ax1.spines:
        ax1.spines[sp_name].set_visible(False)
    ax1.set_title("(a) Direct 36-layer P=512 latency (ms; box = fastest)", pad=7, fontsize=8.7, loc="left", x=-0.26)

    cbar = fig.colorbar(im, cax=cax)
    cbar.set_ticks([0.0, 0.585, 1.0, 2.0])
    cbar.set_ticklabels(["1.0×", "1.5×", "2.0×", "≥4×"])
    cbar.ax.tick_params(labelsize=7.8)
    cbar.set_label("Slowdown", fontsize=8.0, labelpad=2)

    # Panel (b): Pretrained SmolLM3-3B full verification
    v_order = [
        ("ours_orig_qattn_fused_v3", "Bitmap Comp.", COL["oq"], "s", True),
        ("ours_dfs_fused_v3", "DFS Compact", COL["dfs"], "p", True),
        ("ours_gw_fused_v3", "Grouped Walk", COL["gw"], "o", True),
        ("rel_spancast_cuda_mask", "Spancast", COL["spancast"], "D", True),
        ("flashmask_fa2_native_gpu_prep", "FM-Nat (GPU)", COL["fmn"], "^", True),
        ("flashmask_fa2_native_cpu_prep", "FM-Nat (CPU)", COL["fmn"], "^", False),
        ("flashmask_fa2_split_gpu_prep", "FM-Split (GPU)", COL["fms"], "^", True),
        ("flashmask_fa2_split_cpu_prep", "FM-Split (CPU)", COL["fms"], "^", False),
        ("binflash_split_gqa", "BinFlash", COL["bf"], "P", True),
        ("fasttree_split", "FastTree", COL["ft"], "v", True),
        ("rel_sdpa_cuda_mask", "SDPA", COL["sdpa"], "X", True),
    ]
    yv = np.arange(len(v_order))[::-1]
    tots = [ver[k]["total_step_host_ms_mean"] for k, _, _, _, _ in v_order]
    lo_err = [ver[k]["total_step_host_ms_mean"] - ver[k]["total_step_host_5sess_minmax"][0] for k, _, _, _, _ in v_order]
    hi_err = [ver[k]["total_step_host_5sess_minmax"][1] - ver[k]["total_step_host_ms_mean"] for k, _, _, _, _ in v_order]
    preps = [ver[k]["prep_host_ms_mean"] for k, _, _, _, _ in v_order]

    ax2.grid(axis="x", color="#E5E5E5", ls=":", lw=0.6, zorder=0)
    for y in yv:
        ax2.axhline(y, color="#EFEFEF", lw=0.65, zorder=1)
    ax2.errorbar(tots, yv, xerr=[lo_err, hi_err], fmt="none",
                 ecolor="#222222", elinewidth=1.15, capsize=2.8, capthick=0.95, zorder=4)
    for (k, lbl, col, mk, filled), y, t, p, hi in zip(v_order, yv, tots, preps, hi_err):
        ax2.scatter([t], [y], marker=mk, s=36, facecolors=col if filled else "white",
                    edgecolors=col, linewidths=1.15, zorder=5)
        lbl_txt = f"{t:.2f} ms (CPU: {p:.2f})" if p >= 0.10 else f"{t:.2f} ms"
        ax2.text(t + hi + 0.12, y, lbl_txt, va="center", ha="left", fontsize=7.9, color="#222222")

    handles_b = [
        Line2D([0], [0], marker="o", color="none", markerfacecolor="#444444", markeredgecolor="#444444", ms=4.8, label="GPU / zero-prep"),
        Line2D([0], [0], marker="^", color="none", markerfacecolor="white", markeredgecolor="#444444", markeredgewidth=1.1, ms=5.3, label="CPU-prep FlashMask"),
        Line2D([0], [0], color="#222222", lw=1.15, marker="|", ms=5.8, label="5-sess. [min, max]"),
    ]
    ax2.set_yticks(yv)
    ax2.set_yticklabels([l for _, l, _, _, _ in v_order], fontsize=8.1)
    ax2.set_xlim(25.75, 33.10)
    ax2.set_ylim(-0.65, 10.65)
    ax2.set_xlabel("Direct total step host wall time (ms; 30 steps × 5 sessions)")
    ax2.set_title("(b) SmolLM3-3B full verification (P = 31–159; CPU prep ≥ 0.1 ms)", pad=6, fontsize=8.5, loc="left", x=-0.26)
    ax2.legend(handles=handles_b, loc="upper right", frameon=True, framealpha=0.96,
               edgecolor="#CCCCCC", fontsize=7.7, handletextpad=0.35)

    save(fig, "fig9_specialized_baselines.pdf")


# ---------------------------------------------------------------------------
# Figure 10: R7 Small-Tree Prefix Length x Execution Context Interaction
# ---------------------------------------------------------------------------
def load_r7_analysis():
    p_art = DATA_ROOT / "r7_small_tree_crossover" / "r7_small_tree_analysis.json"
    if p_art.exists():
        return json.loads(p_art.read_text())
    p_repo = SCRIPT_DIR.parents[2] / "experiments" / "r7_small_tree_crossover" / "r7_small_tree_analysis.json"
    return json.loads(p_repo.read_text())


def load_r8_json(name: str):
    p_art = DATA_ROOT / "r8_cross_arch" / name
    if p_art.exists():
        return json.loads(p_art.read_text())
    p_repo = SCRIPT_DIR.parents[2] / "experiments" / "r8_cross_arch" / name
    return json.loads(p_repo.read_text())


def make_fig10():
    r7 = load_r7_analysis()
    ada_b = load_r8_json("analysis_ada_exp_b.json")["exp_b"]
    h100 = load_r8_json("analysis_h100.json")
    b200 = load_r8_json("analysis_b200.json")

    ps = [32, 64, 128, 256, 512, 1024]
    xs = np.array(ps, dtype=float)

    fig = plt.figure(figsize=(FIG_W, 5.55))
    gs = fig.add_gridspec(3, 1, height_ratios=[1.05, 1.00, 1.05], hspace=0.47, left=0.145, right=0.965, top=0.955, bottom=0.072)
    ax1 = fig.add_subplot(gs[0])
    ax2 = fig.add_subplot(gs[1])
    ax3 = fig.add_subplot(gs[2])

    # Panel (a): Ada R7 standalone vs interleaved 36L latency across P
    bks = [
        ("ours_gw_fused_v3", "Grouped Walk", COL["gw"], "o"),
        ("ours_dfs_fused_v3", "DFS Compact", COL["dfs"], "^"),
        ("ours_orig_qattn_fused_v3", "Bitmap Comp.", COL["oq"], "s"),
    ]
    for bk, lbl, col, mk in bks:
        y_std = [r7["by_prefix"][str(p)]["backends"][bk]["standalone_total_36l_ev_us_mean"] / 1000.0 for p in ps]
        y_int = [r7["by_prefix"][str(p)]["backends"][bk]["interleaved_attn_plus_prep_us_mean"] / 1000.0 for p in ps]
        ax1.plot(xs, y_std, ls="--", marker=mk, ms=3.8, lw=1.15, color=col, mfc="white", mew=1.05, alpha=0.90)
        ax1.plot(xs, y_int, ls="-", marker=mk, ms=4.0, lw=1.35, color=col, label=lbl)

    ax1.axhspan(1.88, 2.18, xmin=0.0, xmax=0.80, color="#EEF2F6", alpha=0.65, zorder=0)
    ax1.text(85, 2.25, "Eager standalone plateau (P ≤ 512)", fontsize=8.0, ha="center", va="bottom", color="#3A4A5A", fontweight="bold")
    ax1.annotate("CI spans 1.0×\n(I_incl = 0.998×)", xy=(1024, 2.34), xytext=(510, 2.66),
                 ha="center", va="center", fontsize=8.0, color="#222222",
                 arrowprops=dict(arrowstyle="->", color="#444444", lw=0.85))
    ax1.set_xscale("log", base=2)
    ax1.set_xticks(ps)
    ax1.set_xticklabels([str(p) for p in ps], fontsize=8.0)
    ax1.set_ylim(0.30, 3.00)
    ax1.set_ylabel("36L attn+prep (ms)", fontsize=8.2)
    ax1.set_title("(a) Ada standalone (dashed) vs. interleaved SmolLM3-3B (solid)", pad=3.5, fontsize=8.2, loc="left")
    handles_a = [
        Line2D([0], [0], color=COL["gw"], marker="o", ms=3.8, lw=1.3, label="Grouped Walk"),
        Line2D([0], [0], color=COL["dfs"], marker="^", ms=3.8, lw=1.3, label="DFS Compact"),
        Line2D([0], [0], color=COL["oq"], marker="s", ms=3.8, lw=1.3, label="Bitmap Comp."),
        Line2D([0], [0], color="#444444", ls="-", lw=1.3, label="Interleaved"),
        Line2D([0], [0], color="#444444", ls="--", lw=1.15, label="Standalone 36L"),
    ]
    ax1.legend(handles=handles_a, loc="center left", bbox_to_anchor=(0.01, 0.455), ncol=2, frameon=True, framealpha=0.95,
               edgecolor="#CCCCCC", fontsize=7.2, columnspacing=0.60, handletextpad=0.30, borderpad=0.35, labelspacing=0.25)
    ax1.tick_params(axis="y", labelsize=8.0)

    # Panel (b): Exp B CUDA Graph isolation across Ada, H100, B200 at P=64 (36L prep-inclusive HW, ms)
    arch_list = [
        ("Ada (sm_89)", ada_b),
        ("H100 (sm_90)", h100["exp_b"]),
        ("B200 (sm_100)", b200["exp_b"]),
    ]
    x_pos = np.arange(len(arch_list), dtype=float)
    w = 0.165
    eg_gw = [ab["by_prefix"]["64"]["backends"]["ours_gw_fused_v3"]["eager_total_hw_us_med"] / 1000.0 for _, ab in arch_list]
    eg_bt = [ab["by_prefix"]["64"]["backends"]["ours_orig_qattn_fused_v3"]["eager_total_hw_us_med"] / 1000.0 for _, ab in arch_list]
    gr_gw = [ab["by_prefix"]["64"]["backends"]["ours_gw_fused_v3"]["graph_total_hw_us_med"] / 1000.0 for _, ab in arch_list]
    gr_bt = [ab["by_prefix"]["64"]["backends"]["ours_orig_qattn_fused_v3"]["graph_total_hw_us_med"] / 1000.0 for _, ab in arch_list]

    ax2.bar(x_pos - 1.65 * w, eg_gw, w, color=COL["gw"], alpha=0.45, edgecolor=COL["gw"], hatch="///", lw=0.9, label="Eager GW")
    ax2.bar(x_pos - 0.60 * w, eg_bt, w, color=COL["oq"], alpha=0.45, edgecolor=COL["oq"], hatch="///", lw=0.9, label="Eager Bitmap")
    ax2.bar(x_pos + 0.55 * w, gr_gw, w, color=COL["gw"], edgecolor="#222222", lw=0.6, label="Graph GW")
    ax2.bar(x_pos + 1.65 * w, gr_bt, w, color=COL["oq"], edgecolor="#222222", lw=0.6, label="Graph Bitmap")

    for i in range(len(arch_list)):
        sp = arch_list[i][1]["by_prefix"]["64"]["backends"]["ours_orig_qattn_fused_v3"]["graph_speedup_hw"]["gmean"]
        ax2.text(x_pos[i] + 1.92 * w, gr_bt[i] + 0.05, f"{gr_bt[i]*1000:.0f}µs\n({sp:.1f}×)",
                 ha="center", va="bottom", fontsize=6.7, fontweight="bold", color="#9A3F00")
        ax2.text(x_pos[i] + 0.32 * w, gr_gw[i] + 0.05, f"{gr_gw[i]*1000:.0f}µs",
                 ha="center", va="bottom", fontsize=6.7, color="#004C78")
        ax2.text(x_pos[i] - 0.60 * w, eg_bt[i] + 0.04, f"{eg_bt[i]:.2f}",
                 ha="center", va="bottom", fontsize=6.8, color="#555555")

    ax2.set_xticks(x_pos)
    ax2.set_xticklabels([lbl for lbl, _ in arch_list], fontsize=8.1)
    ax2.tick_params(axis="y", labelsize=8.0)
    ax2.set_ylim(0.0, 2.40)
    ax2.set_ylabel("36L total HW (ms)", fontsize=8.2)
    ax2.set_title("(b) Standalone CUDA Graph at P=64 (prep+36L, 6 traces × 5 sess.)", pad=3.5, fontsize=8.1, loc="left")
    ax2.legend(loc="upper right", ncol=2, frameon=True, framealpha=0.95, edgecolor="#CCCCCC", fontsize=7.2, columnspacing=0.6, handletextpad=0.3)

    # Panel (c): Paired Bitmap / GW speedup at P=64 across 4 execution contexts on Ada, H100, B200
    ax3.axhspan(1.0, 3.35, color="#FFF3EA", alpha=0.38, zorder=0)
    ax3.axhspan(0.80, 1.0, color="#EEF6FC", alpha=0.45, zorder=0)
    ax3.axhline(1.0, color="#333333", ls="--", lw=0.9, zorder=2)

    ctx_specs = [
        ("Eager Standalone", COL["gw"], "o", -0.24),
        ("Interleaved Attn+Prep", COL["dfs"], "^", -0.08),
        ("Eager Full Step", COL["sdpa"], "D", 0.08),
        ("Graph Standalone (Prep+36L)", COL["oq"], "s", 0.24),
    ]
    arch_data_c = [
        (
            r7["by_prefix"]["64"]["contrasts"]["bitmap_over_gw"]["standalone_total_hw"],
            r7["by_prefix"]["64"]["contrasts"]["bitmap_over_gw"]["interleaved_attn_plus_prep"],
            r7["by_prefix"]["64"]["contrasts"]["bitmap_over_gw"]["interleaved_total_step_hw"],
            ada_b["by_prefix"]["64"]["pairs"]["bitmap_over_gw"]["graph_total_36l_hw_us"],
        ),
        (
            h100["exp_a"]["by_prefix"]["64"]["pairs"]["bitmap_over_gw"]["standalone_total_hw"],
            h100["exp_a"]["by_prefix"]["64"]["pairs"]["bitmap_over_gw"]["interleaved_attn_incl"],
            h100["exp_a"]["by_prefix"]["64"]["pairs"]["bitmap_over_gw"]["interleaved_step_hw"],
            h100["exp_b"]["by_prefix"]["64"]["pairs"]["bitmap_over_gw"]["graph_total_36l_hw_us"],
        ),
        (
            b200["exp_a"]["by_prefix"]["64"]["pairs"]["bitmap_over_gw"]["standalone_total_hw"],
            b200["exp_a"]["by_prefix"]["64"]["pairs"]["bitmap_over_gw"]["interleaved_attn_incl"],
            b200["exp_a"]["by_prefix"]["64"]["pairs"]["bitmap_over_gw"]["interleaved_step_hw"],
            b200["exp_b"]["by_prefix"]["64"]["pairs"]["bitmap_over_gw"]["graph_total_36l_hw_us"],
        ),
    ]
    for ci, (clbl, col, mk, dx) in enumerate(ctx_specs):
        ys = [arch_data_c[ai][ci]["gmean"] for ai in range(3)]
        lo = [arch_data_c[ai][ci]["gmean"] - arch_data_c[ai][ci]["ci95"][0] for ai in range(3)]
        hi = [arch_data_c[ai][ci]["ci95"][1] - arch_data_c[ai][ci]["gmean"] for ai in range(3)]
        ax3.errorbar(x_pos + dx, ys, yerr=[lo, hi], fmt=mk, color=col, ms=4.6, lw=1.25, capsize=2.4, label=clbl, zorder=4)
        if ci == 3:
            for ai in range(3):
                ax3.text(x_pos[ai] + dx - 0.06, ys[ai] + 0.02, f"{ys[ai]:.2f}×", ha="right", va="center", fontsize=8.0, fontweight="bold", color="#9A3F00")

    ax3.set_xticks(x_pos)
    ax3.set_xticklabels([lbl for lbl, _ in arch_list], fontsize=8.1)
    ax3.tick_params(axis="y", labelsize=8.0)
    ax3.set_ylim(0.80, 3.45)
    ax3.set_ylabel("Speedup T_GW / T_Bit", fontsize=8.2)
    ax3.set_title("(c) Cross-architecture Bitmap/GW ratio at P=64 by context (95% CIs)", pad=4, fontsize=8.1, loc="left")
    ax3.legend(loc="upper center", ncol=2, frameon=True, framealpha=0.95, edgecolor="#CCCCCC", fontsize=7.1, columnspacing=0.65, handletextpad=0.3, borderpad=0.32)

    save(fig, "fig10_small_tree_interaction.pdf")


# ---------------------------------------------------------------------------
# Figure 11: Prospective analytical performance model
# ---------------------------------------------------------------------------
def make_fig11():
    p6 = load_json("journal_v2/p6_analytical_model_eval.json")
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(FIG_W, 5.15), gridspec_kw={"height_ratios": [1.14, 1.0]})
    fig.subplots_adjust(left=0.15, right=0.97, top=0.935, bottom=0.12, hspace=0.42)

    coh_style = {
        "ada_sidecar_v2_heldout": ("Ada PyTorch meta (48)", COL["triv"], "o"),
        "ada_sidecar_v3_5ckpt_heldout": ("Ada CUDA retrieval (60)", COL["gw"], "s"),
        "ada_smollm3_36l": ("Ada SmolLM3 36L (18)", COL["oq"], "^"),
        "h100_v2_sidecar_B64": ("H100 PyTorch B=64 (3)", COL["flex"], "P"),
        "h100_v3_sidecar": ("H100 CUDA retrieval (24)", COL["dfs"], "D"),
    }
    rows = p6["rows"]
    assert len(rows) == 153
    ax1.plot([0.65, 2.35], [0.65, 2.35], color="#333333", ls="--", lw=0.9, zorder=1)
    for ck, (lbl, col, mk) in coh_style.items():
        sub = [r for r in rows if r["cohort"] == ck]
        ax1.scatter([r["s_actual"] for r in sub], [r["meta_inclusive_pred"] for r in sub],
                    s=26, color=col, marker=mk, alpha=0.86, edgecolors="white", linewidths=0.3, label=lbl, zorder=3)
    ax1.set_xlim(0.65, 2.35)
    ax1.set_ylim(0.65, 2.35)
    ax1.set_xlabel("Measured speedup (×)")
    ax1.set_ylabel("Predicted speedup (×)")
    ax1.set_title("(a) Prospective speedup predictions (n = 153)", pad=4, fontsize=8.8)
    ax1.legend(loc="upper left", frameon=True, framealpha=0.95, edgecolor="#CCCCCC", handletextpad=0.3, fontsize=7.8)

    cohorts = [
        ("ada_sidecar_v2_B1_B4_host_bound", "PT\nB1,4"),
        ("ada_sidecar_v2_B16_B64_only", "PT\nB16,64"),
        ("ada_sidecar_v3_5ckpt_heldout", "CUDA\n5-ckpt"),
        ("ada_smollm3_36l", "SmolLM3\n36L"),
        ("h100_v2_sidecar_B64", "H100\nPT"),
        ("h100_v3_sidecar", "H100\nCUDA"),
        ("all_combined", "All\n(153)"),
    ]
    cx = np.arange(len(cohorts))
    w = 0.26
    bc = p6["by_cohort"]
    ax2.bar(cx - w, [bc[k]["trivial_1x"]["mean_rel_err_pct"] for k, _ in cohorts], w, color=COL["triv"], label="Constant 1.0×")
    ax2.bar(cx, [bc[k]["f_tree_only"]["mean_rel_err_pct"] for k, _ in cohorts], w, color=COL["ftree"], label="Tree-only")
    ax2.bar(cx + w, [bc[k]["meta_inclusive_pred"]["mean_rel_err_pct"] for k, _ in cohorts], w, color=COL["meta"], label="Metadata-inclusive")
    ax2.set_xticks(cx)
    ax2.set_xticklabels([l for _, l in cohorts], fontsize=8.0)
    ax2.set_ylim(0, 39)
    ax2.set_ylabel("Mean rel. error (%)")
    ax2.set_title("(b) Prediction error vs. simpler baselines (lower is better)", pad=4, fontsize=8.8)
    ax2.legend(loc="upper right", frameon=True, framealpha=0.95, edgecolor="#CCCCCC", fontsize=7.8)

    save(fig, "fig11_analytical_model.pdf")


if __name__ == "__main__":
    make_fig1()
    make_fig2()
    make_fig3()
    make_fig4()
    make_fig5()
    make_fig6()
    make_fig7()
    make_fig8()
    make_fig9()
    make_fig10()
    make_fig11()
