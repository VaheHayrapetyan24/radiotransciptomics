"""
Slide figure: Results: all three models (low-rank baseline, Transformer, FMCIB low rank; pre-operative
inputs only) on the 2,000-HVG runs of the thesis (1,765 genes selected in all five folds, pooled out-of-fold, n = 117),
laid out like results_transformer_vs_baseline_slide. Top: the three pairwise per-gene r scatters
(as in thesis Fig. gene_scatter). Bottom left: the main metrics side by side (thesis Table
main_results). Bottom right: the three paired bootstrap differences (thesis Table paired_differences).

Everything is read from the comparison reports, nothing is recomputed except the scatter stats:
  outputs/comparison_preop/slides/{per_gene,summary,pairwise}.csv
  baseline = outputs/baseline_preop_demo_semantic_1797081580/gse_pca,
  tv3_preop_2stage = outputs/run_1797079795 (shuffled-imaging twin outputs/run_1797107682,
  sweep_configs/preop/transformer_v3_preop_two_stage_shuffled.yaml),
  lowrank_fmcib = outputs/run_1797076356 (shuffled-imaging twin outputs/run_1797076499)
  The three models' metrics and pairwise CIs equal the thesis report
  outputs/comparison_preop/two_stage_vs_semantic_offset (same runs, same bootstrap seed).

    uv run python -m scripts.figures.results_three_models_slide

Writes outputs/results_three_models_slide.png and .svg.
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
BASE, TRANS, LOWR = "baseline", "tv3_preop_2stage", "lowrank_fmcib"
SHUF = {TRANS: "tv3_preop_2stage_shuffled", LOWR: "lowrank_fmcib_shuffled"}  # imaging shuffled across patients

NAME = {BASE: "Baseline", TRANS: "Transformer", LOWR: "FMCIB low rank"}
SHORT = {BASE: "baseline", TRANS: "Transformer", LOWR: "FMCIB"}
MCOLOR = {BASE: COLOR["m_baseline"], TRANS: COLOR["m_transformer"], LOWR: COLOR["m_lowrank"]}


def scatter(fig, ax, per_gene, mx, my, lim):
    rx, ry = per_gene[f"{mx}_r"], per_gene[f"{my}_r"]
    sx = per_gene[f"{mx}_significant"].astype(bool)
    sy = per_gene[f"{my}_significant"].astype(bool)
    groups = [
        ("neither", ~sx & ~sy, COLOR["sig_neither"]),
        (f"{SHORT[mx]} only", sx & ~sy, MCOLOR[mx]),
        (f"{SHORT[my]} only", sy & ~sx, MCOLOR[my]),
        ("both", sx & sy, COLOR["sig_both"]),
    ]
    for name, mask, colour in groups:
        ax.scatter(rx[mask], ry[mask], s=3, c=colour, lw=0, alpha=0.8, rasterized=True,
                   label=f"{name} ({int(mask.sum())})")
    ax.plot(lim, lim, color=COLOR["text2"], lw=0.9, ls="--", zorder=0)
    ax.axhline(0, color="#c8c8c8", lw=0.5, zorder=0)
    ax.axvline(0, color="#c8c8c8", lw=0.5, zorder=0)
    ax.set(xlim=lim, ylim=lim, aspect="equal")
    ticks = np.arange(lim[0], lim[1] + 1e-9, 0.2).round(1)
    ax.set(xticks=ticks, yticks=ticks)
    ax.set_xlabel(f"{NAME[mx]}: r", fontsize=SIZE["caption"], color=COLOR["text2"], labelpad=1)
    ax.set_ylabel(f"{NAME[my]}: r", fontsize=SIZE["caption"], color=COLOR["text2"], labelpad=1)
    ax.tick_params(labelsize=SIZE["tick"], colors=COLOR["text2"], length=2, pad=1.5)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    leg = ax.legend(title="Significant in", frameon=False, loc="lower right", bbox_to_anchor=(1.16, -0.02),
                    fontsize=SIZE["tick"], title_fontsize=SIZE["tick"], alignment="left",
                    handletextpad=0.1, markerscale=2.2, labelspacing=0.2, borderaxespad=0.2)
    leg.get_title().set_color(COLOR["text2"])

    delta = ry - rx
    corr = np.corrcoef(rx, ry)[0, 1]
    ax.text(0.03, 0.98,
            f"median Δr {signed(delta.median())}\n"
            f"above diagonal {(delta > 0).mean():.0%}\n"
            f"r between models {corr:.2f}",
            transform=ax.transAxes, va="top", fontsize=SIZE["tick"], color=COLOR["text"], linespacing=1.3)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default="outputs/results_three_models_slide")
    ap.add_argument("--no-title", action="store_true", help="leave out the title and subtitle")
    args = ap.parse_args()

    per_gene = pd.read_csv(CMP / "per_gene.csv")
    summary = pd.read_csv(CMP / "summary.csv").set_index("model")
    pairwise = pd.read_csv(CMP / "pairwise.csv").set_index("comparison")
    shuf = {m: pairwise.loc[f"{SHUF[m]} - {m}"].delta_mean_r for m in (TRANS, LOWR)}
    models = [BASE, TRANS, LOWR]
    s = {m: summary.loc[m] for m in models}

    fig = new_slide()
    top = slide_title(fig, "Results: All Three Models",
                      "2,000 HVGs per fold · 1,765 genes selected in all 5 folds · "
                      "pre-operative inputs · pooled out-of-fold, n = 117 patients",
                      show=not args.no_title)
    L0, R1 = MARGIN_X, 1 - MARGIN_X

    # ---------- three scatters ----------
    section_heading(fig, L0, R1, top - 0.005, "Per-gene correlation, gene by gene", COLOR["rna"])
    r_all = np.concatenate([per_gene[f"{m}_r"] for m in models])
    # extra room above and below the data, so the stats text (top left) and the legend (bottom right)
    # never cover a gene
    lim = [np.floor((r_all.min() - 0.25) * 10) / 10, np.ceil((r_all.max() + 0.25) * 10) / 10]
    pairs = [(BASE, TRANS), (BASE, LOWR), (TRANS, LOWR)]
    ax_h = 0.31
    ax_w = ax_h * fig.get_figheight() / fig.get_figwidth()  # square axes
    ax_y = top - 0.045 - ax_h
    slot = (R1 - L0) / 3
    for i, (mx, my) in enumerate(pairs):
        ax_x = L0 + i * slot + 0.045 + (slot - 0.045 - ax_w) / 2
        scatter(fig, fig.add_axes([ax_x, ax_y, ax_w, ax_h]), per_gene, mx, my, lim)

    # ---------- metrics table ----------
    ty = ax_y - 0.085
    T0, T1 = L0, 0.6
    section_heading(fig, T0, T1, ty, "Metrics", COLOR["rna"])
    cx = [T0 + 0.27, T0 + 0.385, T0 + 0.5]
    y = ty - 0.03
    for c, m in zip(cx, models):
        fig.text(c, y, NAME[m], fontsize=SIZE["body"], weight="bold", ha="center", va="top")
        fig.add_artist(Line2D([c - 0.045, c + 0.045], [y - 0.03] * 2, color=MCOLOR[m], lw=2.5,
                              transform=fig.transFigure))
    rows = [
        ("Mean per-gene r", [f"{rnd(s[m].pooled_mean_r):.3f}" for m in models]),
        ("Mean per-gene Spearman", [f"{rnd(s[m].pooled_mean_spearman):.3f}" for m in models]),
        ("Mean per-gene R²", [f"{rnd(s[m].pooled_mean_r2):.3f}" for m in models]),
        ("Significant genes", [f"{int(s[m].n_significant)} ({pct(s[m].frac_significant)})" for m in models]),
        ("Genes with r > 0.5", [f"{pct(s[m].frac_r_gt_05)}" for m in models]),
        ("CT shuffled: Δr", ["—", signed(shuf[TRANS]), signed(shuf[LOWR])]),
        ("Inputs", ["demo + sem. CT", "+ PyRad + CT patch", "+ PyRad + FMCIB"]),
        ("Parameters", ["20 ridge maps", "6.8M", "44k"]),
    ]
    best = {i: int(np.argmax([float(v.split()[0].rstrip("%")) for v in vals])) for i, (_, vals) in enumerate(rows[:5])}
    y -= 0.04
    rh = 0.0275
    for i, (label, vals) in enumerate(rows):
        if i % 2 == 0:
            fig.add_artist(Rectangle((T0, y - rh * 0.85), T1 - T0, rh, color=COLOR["track"], lw=0,
                                     transform=fig.transFigure))
        fig.text(T0 + 0.008, y - rh * 0.35, label, fontsize=SIZE["body"], va="center")
        for j, (c, v) in enumerate(zip(cx, vals)):
            fig.text(c, y - rh * 0.35, v, fontsize=SIZE["body"], va="center", ha="center",
                     family=MONO if i < 6 else None, weight="bold" if best.get(i) == j else None)
        y -= rh

    # ---------- paired differences ----------
    P0 = 0.65
    section_heading(fig, P0, R1, ty, "Paired differences in mean r", COLOR["rna"])
    py = ty - 0.055
    for a, b in [(TRANS, BASE), (LOWR, BASE), (LOWR, TRANS)]:
        d = pairwise.loc[f"{a} - {b}"]
        sig = d.ci_low > 0 or d.ci_high < 0
        # colored model ticks in front of the label
        for k, m in enumerate((a, b)):
            fig.add_artist(Line2D([P0 + k * 0.012, P0 + k * 0.012 + 0.008], [py + 0.004] * 2, color=MCOLOR[m],
                                  lw=2.5, transform=fig.transFigure))
        fig.text(P0 + 0.03, py, f"{NAME[a]} − {SHORT[b]}", fontsize=SIZE["body"], va="baseline")
        fig.text(P0 + 0.03, py - 0.042, f"Δr {signed(d.delta_mean_r)}", fontsize=14, weight="bold" if sig else None,
                 va="baseline")
        fig.text(P0 + 0.135, py - 0.03,
                 f"95% CI {signed(d.ci_low)} to {signed(d.ci_high)}"
                 f"{'' if sig else ': n.s.'}\n{d.frac_genes_improved:.0%} of genes improve",
                 fontsize=SIZE["caption"], color=COLOR["text2"] if not sig else COLOR["text"], va="center",
                 linespacing=1.4, weight="bold" if sig else None)
        py -= 0.078

    fig.text(L0, 0.035, "Each dot is a gene; above the dashed line = predicted better by the model on the y axis. "
             "Significant: permutation test, Holm–Šidák, α = 0.05.\n"
             "Δr: paired patient bootstrap, 2,000 resamples. Bold = best value / CI excludes 0. "
             "demo = age, sex, smoking; sem. CT = radiologists' semantic CT features; PyRad = PyRadiomics.",
             fontsize=SIZE["caption"], color=COLOR["text2"], va="center", linespacing=1.3)

    save(fig, args.out)


if __name__ == "__main__":
    main()
