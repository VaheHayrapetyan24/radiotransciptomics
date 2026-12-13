"""
Slide figure: Results: Transformer vs low-rank baseline (pre-operative inputs only), on the 2,000-HVG runs of the thesis
(1,765 genes selected in all five folds, pooled out-of-fold, n = 117). Left: per-gene r scatter
(as in thesis Fig. gene_scatter, panel Transformer vs Baseline). Right: the main metrics and the
paired bootstrap difference (thesis Tables main_results and paired_differences).

Everything is read from the comparison report, nothing is recomputed except the scatter stats:
  outputs/comparison_preop/slides/{per_gene,summary,pairwise}.csv
  baseline = outputs/baseline_preop_demo_semantic_1797081580/gse_pca, tv3_preop_2stage = outputs/run_1797079795

    uv run python -m scripts.figures.results_transformer_vs_baseline_slide

Writes outputs/results_transformer_vs_baseline_slide.png and .svg.
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle

from scripts.figures.style import COLOR, MARGIN_X, MONO, SIZE, new_slide, pct, rnd, save, section_heading, \
    signed, slide_title

CMP = Path("outputs/comparison_preop/slides")
BASE, TRANS, SHUF = "baseline", "tv3_preop_2stage", "tv3_preop_2stage_shuffled"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default="outputs/results_transformer_vs_baseline_slide")
    ap.add_argument("--no-title", action="store_true", help="leave out the title and subtitle")
    args = ap.parse_args()

    per_gene = pd.read_csv(CMP / "per_gene.csv")
    summary = pd.read_csv(CMP / "summary.csv").set_index("model")
    pairwise = pd.read_csv(CMP / "pairwise.csv").set_index("comparison")
    b, t = summary.loc[BASE], summary.loc[TRANS]
    diff = pairwise.loc[f"{TRANS} - {BASE}"]
    shuf = pairwise.loc[f"{SHUF} - {TRANS}"]

    fig = new_slide()
    top = slide_title(fig, "Results: Transformer vs Baseline",
                      "2,000 HVGs per fold · 1,765 genes selected in all 5 folds · "
                      "pre-operative inputs · pooled out-of-fold, n = 117 patients",
                      show=not args.no_title)
    L0, L1, R0, R1 = MARGIN_X, 0.47, 0.53, 1 - MARGIN_X
    c_base, c_trans = COLOR["m_baseline"], COLOR["m_transformer"]

    # ---------- scatter ----------
    section_heading(fig, L0, L1, top - 0.005, "Per-gene correlation, gene by gene", COLOR["rna"])
    ax_h, ax_y = 0.6, 0.115
    ax_w = ax_h * fig.get_figheight() / fig.get_figwidth()  # square axes
    ax_x = L0 + 0.05 + (L1 - L0 - 0.05 - ax_w) / 2
    ax = fig.add_axes([ax_x, ax_y, ax_w, ax_h])
    rx, ry = per_gene[f"{BASE}_r"], per_gene[f"{TRANS}_r"]
    sx = per_gene[f"{BASE}_significant"].astype(bool)
    sy = per_gene[f"{TRANS}_significant"].astype(bool)
    groups = [
        ("neither", ~sx & ~sy, COLOR["sig_neither"]),
        ("baseline only", sx & ~sy, c_base),
        ("Transformer only", sy & ~sx, c_trans),
        ("both", sx & sy, COLOR["sig_both"]),
    ]
    for name, mask, colour in groups:
        ax.scatter(rx[mask], ry[mask], s=5, c=colour, lw=0, alpha=0.8, rasterized=True,
                   label=f"{name} ({int(mask.sum())})")
    r_all = np.r_[rx, ry]
    lim = [np.floor((r_all.min() - 0.05) * 10) / 10, np.ceil((r_all.max() + 0.05) * 10) / 10]
    ax.plot(lim, lim, color=COLOR["text2"], lw=0.9, ls="--", zorder=0)
    ax.axhline(0, color="#c8c8c8", lw=0.5, zorder=0)
    ax.axvline(0, color="#c8c8c8", lw=0.5, zorder=0)
    ax.set(xlim=lim, ylim=lim, aspect="equal")
    ax.set_xlabel("Baseline: per-gene r", fontsize=SIZE["caption"], color=COLOR["text2"])
    ax.set_ylabel("Transformer: per-gene r", fontsize=SIZE["caption"], color=COLOR["text2"])
    ax.tick_params(labelsize=SIZE["tick"], colors=COLOR["text2"], length=2)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    leg = ax.legend(title="Significant in", frameon=False, loc="lower right",
                    fontsize=SIZE["caption"], title_fontsize=SIZE["caption"], alignment="left",
                    handletextpad=0.2, markerscale=2.2, labelspacing=0.35, borderaxespad=0.3)
    leg.get_title().set_color(COLOR["text2"])

    delta = ry - rx
    corr = np.corrcoef(rx, ry)[0, 1]
    ax.text(0.03, 0.97,
            f"median Δr {signed(delta.median())}\n"
            f"above diagonal {(delta > 0).mean():.0%}\n"
            f"r between models {corr:.2f}",
            transform=ax.transAxes, va="top", fontsize=SIZE["caption"], color=COLOR["text"], linespacing=1.5)
    fig.text(L0, 0.03, "Each dot is a gene; above the dashed line = predicted better by the Transformer.\n"
             "Significant: permutation test, Holm–Šidák, α = 0.05. demo = age, sex, smoking; sem. CT = semantic CT; "
             "PyRad = PyRadiomics.",
             fontsize=SIZE["caption"], color=COLOR["text2"], va="center", linespacing=1.3)

    # ---------- metrics table ----------
    section_heading(fig, R0, R1, top - 0.005, "Metrics", COLOR["rna"])
    cx = [R0 + 0.27, R0 + 0.385]  # column centres: baseline, transformer
    y = top - 0.04
    fig.text(cx[0], y, "Baseline", fontsize=SIZE["body"], weight="bold", ha="center", va="top")
    fig.text(cx[1], y, "Transformer", fontsize=SIZE["body"], weight="bold", ha="center", va="top")
    for c, colour in zip(cx, (c_base, c_trans)):
        fig.add_artist(Line2D(
            [c - 0.045, c + 0.045], [y - 0.038] * 2, color=colour, lw=2.5, transform=fig.transFigure))
    rows = [
        ("Mean per-gene r", f"{rnd(b.pooled_mean_r):.3f}", f"{rnd(t.pooled_mean_r):.3f}"),
        ("Median per-gene r", f"{rnd(b.pooled_median_r):.3f}", f"{rnd(t.pooled_median_r):.3f}"),
        ("Mean per-gene Spearman", f"{rnd(b.pooled_mean_spearman):.3f}", f"{rnd(t.pooled_mean_spearman):.3f}"),
        ("Mean per-gene R²", f"{rnd(b.pooled_mean_r2):.3f}", f"{rnd(t.pooled_mean_r2):.3f}"),
        ("Significant genes", f"{int(b.n_significant)} ({pct(b.frac_significant)})",
         f"{int(t.n_significant)} ({pct(t.frac_significant)})"),
        ("Genes with r > 0.5", f"{pct(b.frac_r_gt_05)}", f"{pct(t.frac_r_gt_05)}"),
        ("Inputs", "demo + sem. CT", "+ PyRad + CT patch"),
        ("Parameters", "20 ridge maps", "6.8M"),
    ]
    y -= 0.055
    for i, (label, vb, vt) in enumerate(rows):
        if i % 2 == 0:
            fig.add_artist(Rectangle(
                (R0, y - 0.03), R1 - R0, 0.036, color=COLOR["track"], lw=0, transform=fig.transFigure))
        fig.text(R0 + 0.008, y - 0.012, label, fontsize=SIZE["body"], va="center")
        mono = i < 6
        for c, v in zip(cx, (vb, vt)):
            fig.text(c, y - 0.012, v, fontsize=SIZE["body"], va="center", ha="center",
                     family=MONO if mono else None)
        y -= 0.036

    # ---------- paired difference ----------
    dy = y - 0.075
    section_heading(fig, R0, R1, dy, "Paired difference: Transformer − baseline", COLOR["rna"])
    big = dy - 0.04
    fig.text(R0, big, f"Δr {signed(diff.delta_mean_r)}", fontsize=20, weight="bold", va="top")
    sig = diff.ci_low > 0 or diff.ci_high < 0
    fig.text(R0, big - 0.068, f"95% CI {signed(diff.ci_low)} to {signed(diff.ci_high)}: "
             f"{'significant' if sig else 'not significant'}\n"
             "paired patient bootstrap, 2,000 resamples",
             fontsize=SIZE["body"], va="top", linespacing=1.5)
    fig.text(R0 + 0.23, big - 0.005,
             f"{diff.frac_genes_improved:.0%} of genes improve\n"
             f"{int(diff.n_significant_in_both)} genes significant in both\n"
             f"CT shuffled across patients: Δr {signed(shuf.delta_mean_r)}",
             fontsize=SIZE["caption"], color=COLOR["text2"], va="top", linespacing=1.5)

    save(fig, args.out)


if __name__ == "__main__":
    main()
