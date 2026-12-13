"""
Slide figure: Results: genes well predicted by all three models (low-rank baseline, Transformer, FMCIB low
rank; pre-operative inputs only) on the 2,000-HVG runs of the thesis (1,765 genes selected in all five folds, pooled out-of-fold, n = 117).

"Well predicted by all" = significant in all three models (permutation test, Holm–Šidák, α = 0.05).
Top: heatmap of per-gene r for the top 25 of those genes, ranked by their lowest r across the three models.
Bottom left: metrics of each model on the shared genes. Bottom right: overlap counts.

Read from outputs/comparison_preop/slides/per_gene.csv (same runs as results_three_models_slide; the
per-gene r are those of the thesis report outputs/comparison_preop/two_stage_vs_semantic_offset).

    uv run python -m scripts.figures.results_shared_genes_slide

Writes outputs/results_shared_genes_slide.png and .svg.
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle

from scripts.figures.style import COLOR, MARGIN_X, MONO, SIZE, new_slide, pct, rnd, save, section_heading, \
    slide_title

CMP = Path("outputs/comparison_preop/slides")
BASE, TRANS, LOWR = "baseline", "tv3_preop_2stage", "lowrank_fmcib"
MODELS = [BASE, TRANS, LOWR]
NAME = {BASE: "Baseline", TRANS: "Transformer", LOWR: "FMCIB low rank"}
MCOLOR = {BASE: COLOR["m_baseline"], TRANS: COLOR["m_transformer"], LOWR: COLOR["m_lowrank"]}
N_SHOW = 25
VMIN, VMAX = 0.35, 0.55
R_HI = 0.45  # "high r" cutoff for the counts (few genes reach 0.5 with pre-operative inputs)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default="outputs/results_shared_genes_slide")
    ap.add_argument("--comparison", type=Path, default=CMP, help="compare_models report directory")
    ap.add_argument("--no-title", action="store_true", help="leave out the title and subtitle")
    args = ap.parse_args()

    pg = pd.read_csv(args.comparison / "per_gene.csv").set_index("gene")
    n_genes = len(pg)
    sig = pg[[f"{m}_significant" for m in MODELS]].astype(bool)
    n_sig = sig.sum(axis=1)
    shared = pg[n_sig == 3].copy()
    r = shared[[f"{m}_r" for m in MODELS]]
    shared["min_r"] = r.min(axis=1)
    top = shared.sort_values("min_r", ascending=False).head(N_SHOW)

    fig = new_slide()
    y_top = slide_title(fig, "Results: Genes Well Predicted by All",
                        f"Significant in all three models: {len(shared)} of {n_genes:,} genes · "
                        "pooled out-of-fold, n = 117 patients",
                        show=not args.no_title)
    L0, R1 = MARGIN_X, 1 - MARGIN_X

    # ---------- heatmap: models x genes ----------
    section_heading(fig, L0, R1, y_top - 0.005,
                    f"Top {N_SHOW} shared genes, per-gene r (ranked by lowest r of the three)", COLOR["rna"])
    hx0, hx1 = L0 + 0.115, R1 - 0.045
    hh = 0.18
    hy = y_top - 0.06 - hh
    ax = fig.add_axes([hx0, hy, hx1 - hx0, hh])
    cmap = LinearSegmentedColormap.from_list("r", [COLOR["mid"], "#9fd4a8", COLOR["rna"], "#003d0a"])
    vals = top[[f"{m}_r" for m in MODELS]].to_numpy().T
    im = ax.imshow(vals, cmap=cmap, vmin=VMIN, vmax=VMAX, aspect="auto", interpolation="nearest")
    for i in range(vals.shape[0]):
        for j in range(vals.shape[1]):
            v = vals[i, j]
            ax.text(j, i, f"{v:.2f}".lstrip("0"), ha="center", va="center", fontsize=SIZE["tick"],
                    color="white" if v > VMIN + 0.6 * (VMAX - VMIN) else COLOR["text"])
    ax.set_xticks(range(N_SHOW))
    ax.set_xticklabels(top.index, rotation=50, ha="right", rotation_mode="anchor", fontsize=SIZE["tick"],
                       style="italic")
    ax.set_yticks([])
    ax.tick_params(length=0, pad=2)
    for s in ax.spines.values():
        s.set_visible(False)
    # model labels with color ticks, left of the rows
    bb = ax.get_position()
    row_h = bb.height / 3
    for i, m in enumerate(MODELS):
        yy = bb.y1 - (i + 0.5) * row_h
        fig.add_artist(Line2D([L0, L0 + 0.01], [yy] * 2, color=MCOLOR[m], lw=3, transform=fig.transFigure))
        fig.text(L0 + 0.016, yy, NAME[m], fontsize=SIZE["body"], va="center")
    cax = fig.add_axes([hx1 + 0.012, hy, 0.008, hh])
    cb = fig.colorbar(im, cax=cax, ticks=[0.35, 0.45, 0.55])
    cb.outline.set_visible(False)
    cb.ax.tick_params(labelsize=SIZE["tick"], colors=COLOR["text2"], length=2, pad=1.5)
    cb.ax.set_title("r", fontsize=SIZE["tick"], color=COLOR["text2"], pad=3)

    # ---------- metrics table ----------
    ty = hy - 0.175
    T0, T1 = L0, 0.6
    section_heading(fig, T0, T1, ty, f"Metrics on the {len(shared)} shared genes", COLOR["rna"])
    cx = [T0 + 0.27, T0 + 0.385, T0 + 0.5]
    y = ty - 0.03
    for c, m in zip(cx, MODELS):
        fig.text(c, y, NAME[m], fontsize=SIZE["body"], weight="bold", ha="center", va="top")
        fig.add_artist(Line2D([c - 0.045, c + 0.045], [y - 0.03] * 2, color=MCOLOR[m], lw=2.5,
                              transform=fig.transFigure))
    col = {m: shared[f"{m}_r"] for m in MODELS}
    allr = {m: pg[f"{m}_r"] for m in MODELS}
    rows = [
        ("Mean r", [f"{rnd(col[m].mean()):.3f}" for m in MODELS]),
        ("Median r", [f"{rnd(col[m].median()):.3f}" for m in MODELS]),
        ("Range of r", [f"{col[m].min():.2f}–{col[m].max():.2f}" for m in MODELS]),
        (f"Genes with r > {R_HI}", [f"{int((col[m] > R_HI).sum())}" for m in MODELS]),
        (f"Mean r, all {n_genes:,} genes", [f"{rnd(allr[m].mean()):.3f}" for m in MODELS]),
    ]
    best = {i: int(np.argmax([float(v.split("–")[0]) for v in vals])) for i, (_, vals) in enumerate(rows)
            if i in (0, 1, 3, 4)}
    y -= 0.04
    rh = 0.034
    for i, (label, vals) in enumerate(rows):
        if i % 2 == 0:
            fig.add_artist(Rectangle((T0, y - rh * 0.85), T1 - T0, rh, color=COLOR["track"], lw=0,
                                     transform=fig.transFigure))
        fig.text(T0 + 0.008, y - rh * 0.35, label, fontsize=SIZE["body"], va="center",
                 color=COLOR["text2"] if i == 4 else COLOR["text"])
        for j, (c, v) in enumerate(zip(cx, vals)):
            fig.text(c, y - rh * 0.35, v, fontsize=SIZE["body"], va="center", ha="center", family=MONO,
                     weight="bold" if best.get(i) == j else None,
                     color=COLOR["text2"] if i == 4 else COLOR["text"])
        y -= rh

    # ---------- overlap ----------
    P0 = 0.65
    section_heading(fig, P0, R1, ty, "Overlap", COLOR["rna"])
    py = ty - 0.065
    counts = n_sig.value_counts()
    both_hi = int((pg[[f"{m}_r" for m in MODELS]].min(axis=1) > R_HI).sum())
    facts = [
        (f"{counts.get(3, 0)}", f"significant in all 3 ({pct(counts.get(3, 0) / n_genes)})", True),
        (f"{counts.get(0, 0):,}", "significant in none", False),
        (f"{both_hi}", f"r > {R_HI} in all 3", False),
    ]
    num_x = P0 + 0.07  # numbers right-aligned here, label starts just after
    for big, label, bold in facts:
        fig.text(num_x, py, big, fontsize=14, weight="bold" if bold else None, ha="right", va="baseline",
                 family=MONO)
        fig.text(num_x + 0.015, py, label, fontsize=SIZE["body"], va="baseline")
        py -= 0.062

    fig.text(L0, 0.035, "Significant: permutation test, Holm–Šidák, α = 0.05. r = Pearson r between predicted and "
             "measured expression, pooled over the 5 out-of-fold predictions.\nBold = best of the three.",
             fontsize=SIZE["caption"], color=COLOR["text2"], va="center", linespacing=1.3)

    save(fig, args.out)


if __name__ == "__main__":
    main()
