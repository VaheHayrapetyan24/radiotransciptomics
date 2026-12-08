"""
Slide figure: Models: Clinical Baseline, step 1. How the 20 gene axes are made from TCGA.

Left: the four steps, as in utils/data/tcga.py (TCGAAxes.axes): TCGA lung RNA-seq ->
the fold's genes -> z-score per gene within TCGA -> PCA, keep the top 20 axes (W, 20 x G).
Right: what the axes capture, computed here with the same TCGAAxes code on the 1,765 genes
shared by all folds (read from a baseline run's per-gene table): variance explained per axis,
and TCGA tumors on axes 1 and 2 coloured by LUAD / LUSC.

    uv run python -m scripts.figures.models_baseline_axes_slide

Writes outputs/models_baseline_axes_slide.png and .svg. Style: scripts/figures/style.py.
"""

import argparse

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

from scripts.figures.style import COLOR, MARGIN_X, SIZE, new_slide, save, section_heading, slide_title
from utils.data.tcga import TCGAAxes

TCGA_NPZ = "data/tcga_lung/tcga_lung_fpkm.npz"
GENES_CSV = "outputs/baseline_clinical_1794489420/tcga_pca/cv_per_gene.csv"  # the 1,765 shared genes
K, N_BARS = 20, 30


def step_box(fig, x0, x1, y_top, h, num, title, detail, edge):
    fig.add_artist(
        FancyBboxPatch((x0, y_top - h), x1 - x0, h, boxstyle="round,pad=0,rounding_size=0.008", fc="white",
                       ec=edge, lw=1.2, transform=fig.transFigure, mutation_aspect=11.02 / 6.2)
    )
    fig.text(x0 + 0.012, y_top - 0.018, num, fontsize=SIZE["section"], weight="bold", color=edge, va="top")
    fig.text(x0 + 0.04, y_top - 0.02, title, fontsize=SIZE["body"], weight="bold", va="top")
    fig.text(x0 + 0.04, y_top - 0.055, detail, fontsize=SIZE["caption"], color=COLOR["text2"], va="top",
             linespacing=1.3)


def axes_data(log_base):
    per_gene = pd.read_csv(GENES_CSV)
    genes = per_gene.loc[per_gene["n_folds"] == 5, "gene"].tolist()  # genes selected in all 5 folds
    tcga = TCGAAxes(TCGA_NPZ, log_base)
    genes = [g for g in genes if g in tcga.gene_to_col]
    W, explained = tcga.axes(genes, K)
    # the same z-scored matrix TCGAAxes uses, for per-axis variance and the sample scores
    z = tcga.expr[:, [tcga.gene_to_col[g] for g in genes]]
    z = (z - z.mean(axis=0)) / np.maximum(z.std(axis=0, ddof=1), 1e-6)
    sv = np.linalg.svd(z - z.mean(axis=0), compute_uv=False)
    var = sv**2 / (sv**2).sum()
    project = np.load(TCGA_NPZ, allow_pickle=True)["project"].astype(str)
    return len(genes), explained, var, z @ W[:2].T, project


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default="outputs/models_baseline_axes_slide")
    ap.add_argument("--log-base", type=float, default=10)
    ap.add_argument("--no-title", action="store_true", help="leave out the title and subtitle")
    args = ap.parse_args()

    n_genes, explained, var, scores, project = axes_data(args.log_base)
    print(f"{n_genes} genes: {K} axes explain {explained:.1%} of TCGA variance")

    fig = new_slide()
    top = slide_title(fig, "Models: Clinical Baseline", "Step 1: gene axes from TCGA, fixed before any training",
                      show=not args.no_title, underline=COLOR["m_baseline"])
    L0, L1, R0, R1 = MARGIN_X, 0.45, 0.5, 1 - MARGIN_X
    green = COLOR["rna"]

    # ---------- steps ----------
    section_heading(fig, L0, L1, top - 0.005, "From TCGA to 20 gene axes", green)
    steps = [
        ("TCGA lung RNA-seq", "1,017 tumors (516 LUAD + 501 LUSC),\nprocessed the same way as GSE103584"),
        ("Keep the fold's genes", "the genes selected on GSE103584 for this fold\n(≈ 2,000 highly variable genes)"),
        ("Standardize each gene", "z-score within TCGA; TCGA statistics are\nnever mixed with GSE103584"),
        ("PCA, keep the top 20 axes", "W (20 × genes): each axis is a weighted set of\ngenes that rise and fall together"),
    ]
    h, gap = 0.105, 0.03
    y = top - 0.045
    for i, (t, d) in enumerate(steps):
        step_box(fig, L0, L1, y, h, str(i + 1), t, d, green)
        if i < len(steps) - 1:
            fig.add_artist(FancyArrowPatch((L0 + 0.02, y - h), (L0 + 0.02, y - h - gap), arrowstyle="-|>",
                                           mutation_scale=8, color=COLOR["text2"], lw=1.2, transform=fig.transFigure))
        y -= h + gap
    fig.text(L0, y - 0.005,
             "Why TCGA: about 9× more tumors than the main cohort, so how genes vary together\n"
             "is learned from many tumors. Nothing in W is fitted on GSE103584 patients.",
             fontsize=SIZE["body"], va="top", linespacing=1.35)
    fig.text(L0, y - 0.095, "Tested k = 5 to 50 axes: mean r changed by at most 0.004, so k = 20 was kept.",
             fontsize=SIZE["caption"], color=COLOR["text2"], va="top")

    # ---------- what the axes capture ----------
    section_heading(fig, R0, R1, top - 0.005, "What the axes capture", green)
    ax1 = fig.add_axes([R0 + 0.03, 0.47, 0.20, 0.24])
    x = np.arange(1, N_BARS + 1)
    ax1.bar(x, var[:N_BARS] * 100, width=0.75, color=[green if i <= K else "#c8c8c8" for i in x])
    ax1.set_xlabel("axis", fontsize=SIZE["caption"], color=COLOR["text2"])
    ax1.set_ylabel("% of TCGA variance", fontsize=SIZE["caption"], color=COLOR["text2"])
    ax1.set_xticks([1, 10, 20, 30])
    ax1.tick_params(labelsize=SIZE["tick"], colors=COLOR["text2"], length=2)
    for s in ("top", "right"):
        ax1.spines[s].set_visible(False)
    fig.text(R0, 0.755, f"Variance explained per axis", fontsize=SIZE["panel"], va="bottom")
    ax1.text(0.97, 0.95, f"top 20 axes:\n{explained:.0%} of the variance", transform=ax1.transAxes, ha="right",
             va="top", fontsize=SIZE["caption"])

    ax2 = fig.add_axes([R0 + 0.29, 0.47, 0.18, 0.24])
    for lab, col, name in [("LUAD", COLOR["adeno"], "Adenocarcinoma"), ("LUSC", COLOR["squamous"], "Squamous cell")]:
        m = project == lab
        ax2.scatter(scores[m, 0], scores[m, 1], s=4, color=col, alpha=0.7, lw=0, label=name)
    ax2.set_xlabel("axis 1", fontsize=SIZE["caption"], color=COLOR["text2"], labelpad=2)
    ax2.set_ylabel("axis 2", fontsize=SIZE["caption"], color=COLOR["text2"])
    ax2.set_xticks([]); ax2.set_yticks([])
    for s in ("top", "right"):
        ax2.spines[s].set_visible(False)
    ax2.legend(fontsize=SIZE["caption"], frameon=False, markerscale=2.5, loc="upper center", bbox_to_anchor=(0.5, -0.12),
               ncol=2, handletextpad=0.2, columnspacing=1.0)
    fig.text(R0 + 0.255, 0.755, "1,017 TCGA tumors on axes 1 and 2", fontsize=SIZE["panel"], va="bottom")

    fig.text(R0, 0.37,
             "The first axes separate adenocarcinoma from squamous cell carcinoma without being told\n"
             "the histology: the axes follow real tumor biology.",
             fontsize=SIZE["body"], va="top", linespacing=1.35)
    fig.text(R0, 0.27,
             f"Shown for the {n_genes:,} genes shared by all five folds. Each fold computes its own axes\n"
             "on its own genes in the same way.",
             fontsize=SIZE["caption"], color=COLOR["text2"], va="top", linespacing=1.3)

    save(fig, args.out)


if __name__ == "__main__":
    main()
