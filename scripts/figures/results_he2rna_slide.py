"""
Slide figure: Results: our best model (low-rank residual model with FMCIB) vs HE2RNA
(Schmauch et al. 2020) on TCGA lung, as in the thesis section "Comparison with HE2RNA"
(Table he2rna, Table all_genes, Table r_needed and the four reasons HE2RNA has the advantage).

Left: the side-by-side table (pre-operative inputs only). Our 1,765-HVG column is read from
outputs/comparison_preop/slides/summary.csv (lowrank_fmcib = outputs/run_1797076356); the all-genes
column (10,595 genes, outputs/run_1797093369) and the HE2RNA column are the thesis numbers
(HE2RNA's are from their paper). The table's "r needed for significance" row is the observed one
(HE2RNA: as reported; ours: the r range where genes start to pass, thesis Table he2rna). The small
table on the right is recomputed here with the thesis formula (one-sided t approximation, first Holm–Šidák step, alpha = 0.05; nu = n - 6 for our pooled
setting, n - 2 for HE2RNA).
Right: why the comparison is loose and favors HE2RNA.

    uv run python -m scripts.figures.results_he2rna_slide

Writes outputs/results_he2rna_slide.png and .svg.
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
from scipy.stats import t as t_dist

from scripts.figures.style import COLOR, MARGIN_X, MONO, SIZE, new_slide, pct, rnd, save, section_heading, \
    slide_title

CMP = Path("outputs/comparison_preop/slides")
HIST = "#c2417a"  # H&E / histology hue, as on he2rna_slide
OURS = COLOR["m_lowrank"]

# All-genes run (outputs/run_1797093369, pooled/pooled_per_gene.csv), thesis Table all_genes.
ALL = dict(n_genes=10_595, mean_r=0.116, n_sig=344, n_r_gt_020=2_630)


def r_needed(n, genes, nu, alpha=0.05):
    p = 1 - (1 - alpha) ** (1 / genes)
    ts = t_dist.isf(p, nu)
    return ts / np.sqrt(nu + ts**2)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default="outputs/results_he2rna_slide")
    ap.add_argument("--comparison", type=Path, default=CMP, help="compare_models report directory")
    ap.add_argument("--no-title", action="store_true", help="leave out the title and subtitle")
    args = ap.parse_args()

    s = pd.read_csv(args.comparison / "summary.csv").set_index("model").loc["lowrank_fmcib"]
    hvg = int(s.n_genes)
    rn = {k: r_needed(*v) for k, v in {
        "hvg": (117, hvg, 111),
        "ours_30k": (117, 30_839, 111), "he_30k": (1046, 30_839, 1044)}.items()}

    fig = new_slide()
    top = slide_title(fig, "Results: Best Model vs HE2RNA",
                      "FMCIB low rank (CT + demographics, n = 117) vs HE2RNA on TCGA lung (H&E, 1,046 slides) · "
                      "a loose comparison, not a ranking",
                      show=not args.no_title)
    L0, R1 = MARGIN_X, 1 - MARGIN_X

    # ---------- table ----------
    T0, T1 = L0, 0.595
    section_heading(fig, T0, T1, top - 0.005, "Side by side", COLOR["rna"])
    cx = [T0 + 0.235, T0 + 0.39, T0 + 0.5]  # HE2RNA | ours HVGs | ours all genes
    y = top - 0.045
    fig.text(cx[0], y, "HE2RNA", fontsize=SIZE["body"], weight="bold", ha="center", va="top")
    fig.text(cx[0], y - 0.026, "TCGA lung (LUAD + LUSC)", fontsize=SIZE["caption"], color=COLOR["text2"],
             ha="center", va="top")
    fig.add_artist(Line2D([cx[0] - 0.075, cx[0] + 0.075], [y - 0.058] * 2, color=HIST, lw=2.5,
                          transform=fig.transFigure))
    mid = (cx[1] + cx[2]) / 2
    fig.text(mid, y, "Ours: FMCIB low rank", fontsize=SIZE["body"], weight="bold", ha="center", va="top")
    fig.text(cx[1], y - 0.026, f"{hvg:,} HVGs", fontsize=SIZE["caption"], color=COLOR["text2"], ha="center",
             va="top")
    fig.text(cx[2], y - 0.026, f"all genes ({ALL['n_genes']:,})", fontsize=SIZE["caption"], color=COLOR["text2"], ha="center", va="top")
    fig.add_artist(Line2D([cx[1] - 0.05, cx[2] + 0.05], [y - 0.058] * 2, color=OURS, lw=2.5,
                          transform=fig.transFigure))

    n_gt = int(s.n_r_gt_he2rna_lung_r_sign)
    # (label, HE2RNA, ours HVGs, ours all genes or None = spans both, bold column index or None, mono)
    rows = [
        ("Input", "H&E slide of the same\ntissue that was sequenced", "CT (semantic, radiomics, FMCIB)\n+ demographics",
         None, 0, False),
        ("Patients / samples", "1,046 slides", "117", None, 0, True),
        ("Trained on", "all TCGA (~10,500 slides),\nthen fine-tuned", "~94 patients per fold", None, 0, False),
        ("Genes tested", "30,839", f"{hvg:,}", f"{ALL['n_genes']:,}", None, True),
        ("Null for significance", "same network, untrained", "patients permuted within folds", None, None, False),
        ("Correction", "Holm–Šidák, α = 0.05", "Holm–Šidák, α = 0.05", None, None, False),
        ("r needed for significance", "0.20", "≈ 0.35–0.39", "≈ 0.35–0.42", 0, True),
        ("Significant genes", "15,391 (≈ 50%)", f"{int(s.n_significant)} ({pct(s.frac_significant, 0)})",
         f"{ALL['n_sig']} ({pct(ALL['n_sig'] / ALL['n_genes'], 0)})", 0, True),
        ("Mean per-gene r", "not reported", f"{rnd(s.pooled_mean_r):.3f}", f"{ALL['mean_r']:.3f}", None, True),
        ("Genes with r > 0.20", "≥ 15,391 (≥ 50%)", f"{n_gt:,} ({pct(n_gt / hvg, 0)})",
         f"{ALL['n_r_gt_020']:,} ({pct(ALL['n_r_gt_020'] / ALL['n_genes'], 0)})", None, True),
    ]
    y -= 0.075
    for i, (label, he, o1, o2, bold, mono) in enumerate(rows):
        rh = 0.056 if "\n" in he + o1 else 0.036
        if i % 2 == 0:
            fig.add_artist(Rectangle((T0, y - rh), T1 - T0, rh, color=COLOR["track"], lw=0,
                                     transform=fig.transFigure))
        yc = y - rh / 2
        kw = dict(fontsize=SIZE["body"], va="center", ha="center", linespacing=1.2)
        fig.text(T0 + 0.008, yc, label, fontsize=SIZE["body"], va="center")
        fig.text(cx[0], yc, he, weight="bold" if bold == 0 else None, family=MONO if mono and he[0] in "0123456789≥"
                 else None, **kw)
        if o2 is None:
            fig.text(mid, yc, o1, family=MONO if mono else None, **kw)
        else:
            fig.text(cx[1], yc, o1, family=MONO if mono else None, **kw)
            fig.text(cx[2], yc, o2, family=MONO if mono else None, **kw)
        y -= rh
    fig.text(T0, y - 0.018, "Bold is the setting that favors HE2RNA. Ours: pooled out-of-fold r; "
             "HE2RNA: r per fold, averaged over 5 folds.",
             fontsize=SIZE["caption"], color=COLOR["text2"], va="top", linespacing=1.35)

    # ---------- why it is not a fair fight ----------
    R0 = 0.635
    section_heading(fig, R0, R1, top - 0.005, "Every difference favors HE2RNA", HIST)
    items = [
        ("Modality", "H&E shows the sequenced tissue at cell level: immune cells,\n"
                     "stroma, proliferation. CT (~1 mm) sees shape, density, texture."),
        ("Sample size sets the bar", "The r needed for significance falls as n grows.\n"
                                     "At n = 117 a gene needs 2–3× the r (table below)."),
        ("Training data", "HE2RNA: one model on ~10,500 TCGA slides. Ours: ~94\n"
                          "patients per fold, no external data (TCGA has no CT)."),
        ("Null hypothesis", "Untrained network vs permuted patients. Both ask \"better\n"
                            "than chance?\", and both get easier with more samples."),
    ]
    yy = top - 0.05
    for head, txt in items:
        fig.text(R0, yy, head, fontsize=SIZE["body"], weight="bold", va="top")
        fig.text(R0, yy - 0.03, txt, fontsize=SIZE["caption"], color=COLOR["text"], va="top", linespacing=1.3)
        yy -= 0.108

    # r needed mini table
    fig.text(R0, yy + 0.005, "r NEEDED IF n WERE THE ONLY DIFFERENCE (SAME t APPROXIMATION)", fontsize=SIZE["group"],
             weight="bold", color=COLOR["text2"], va="top")
    yy -= 0.025
    for i, (lab, v) in enumerate([("n = 117, 1,765 genes", rn["hvg"]), ("n = 117, 30,839 genes", rn["ours_30k"]),
                                  ("n = 1,046, 30,839 genes", rn["he_30k"])]):
        rh = 0.029
        if i % 2 == 0:
            fig.add_artist(Rectangle((R0, yy - rh), R1 - R0, rh, color=COLOR["track"], lw=0,
                                     transform=fig.transFigure))
        fig.text(R0 + 0.008, yy - rh / 2, lab, fontsize=SIZE["body"], va="center")
        fig.text(R1 - 0.01, yy - rh / 2, f"{v:.2f}", fontsize=SIZE["body"], va="center", ha="right", family=MONO,
                 weight="bold" if i == 2 else None)
        yy -= rh
    fig.text(R0, yy - 0.015, "The same t-test formula applied to both settings,\n"
             "so only n and the number of genes differ.",
             fontsize=SIZE["caption"], color=COLOR["text2"], va="top", linespacing=1.35)

    # ---------- takeaway ----------
    fig.add_artist(Line2D([L0, R1], [0.125] * 2, color="#d6d6d6", lw=0.8, transform=fig.transFigure))
    fig.text(L0, 0.095,
             f"Same cutoff r > 0.20: HE2RNA ≥ 50% of all genes · ours {pct(ALL['n_r_gt_020'] / ALL['n_genes'], 0)} "
             f"genome-wide, {pct(n_gt / hvg, 0)} of the most variable genes.",
             fontsize=SIZE["body"], weight="bold", va="center")
    fig.text(L0, 0.055,
             "Computed imaging features add only +0.012 r (not significant) beyond demographics and semantic CT: most of our "
             "signal comes from the radiologists' semantic description of the tumor.\n"
             "HE2RNA: Schmauch et al., "
             "Nat. Commun. 2020.",
             fontsize=SIZE["caption"], color=COLOR["text2"], va="center", linespacing=1.35)

    save(fig, args.out)


if __name__ == "__main__":
    main()
