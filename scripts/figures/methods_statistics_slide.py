"""
Slide figure: the statistics used in the evaluation, in the order they are applied to each gene.

  1. Per-gene Pearson r between predicted and measured expression across patients
     (utils/evaluation/metrics.py, pearson_along).
  2. One-sided permutation p-value, patients shuffled within CV folds
     (utils/evaluation/metrics.py, permutation_pvalues).
  3. Holm–Šidák step-down correction over the m genes, alpha = 0.05
     (utils/evaluation/cross_validation.py, multipletests(method="holm-sidak")).
  4. One-sided t approximation of the r needed to pass the first Holm–Šidák step
     (scripts/compare_models.py, sidak_r_threshold; nu = n - 6 for our pooled 5-fold
     predictions, n - 2 for HE2RNA). The example thresholds are recomputed here.

    uv run python -m scripts.figures.methods_statistics_slide

Mathtext note: no \\hat or \\bar (written to the SVG as stand-alone combining accents);
ŷ is the precomposed character and means use \\overline.

Writes outputs/methods_statistics_slide.png and .svg. Style: scripts/figures/style.py.
"""

import argparse

import numpy as np
from scipy.stats import t as t_dist

from scripts.figures.style import COLOR, MARGIN_X, SIZE, new_slide, save, section_heading, slide_title

FORMULA = 16
NOTE = 10.5


def r_threshold(n, m, df_lost, alpha=0.05):
    p_star = 1 - (1 - alpha) ** (1 / m)
    df = n - df_lost
    t = t_dist.isf(p_star, df)
    return t / np.sqrt(df + t * t)


def panel(fig, x0, x1, y, heading, formulas, notes):
    """Heading with a rule, formulas centered at the given offsets below it, grey notes under them."""
    section_heading(fig, x0, x1, y, heading, COLOR["text"])
    for f, dy in formulas:
        fig.text(x0, y - dy, f, fontsize=FORMULA, va="center")
    fig.text(x0, y - 0.215, notes, fontsize=NOTE, color=COLOR["text2"], va="top", linespacing=1.5)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default="outputs/methods_statistics_slide")
    args = ap.parse_args()

    fig = new_slide()
    slide_title(fig, "Statistics used in the evaluation",
                "Applied to each gene g over the n test patients i;  m genes tested;  α = 0.05")

    L0, L1 = MARGIN_X, 0.475
    R0, R1 = 0.525, 1 - MARGIN_X
    top, bot = 0.80, 0.42

    panel(fig, L0, L1, top, "1   Pearson correlation",
          [(r"$r_g = \dfrac{\sum\,(y_{ig}-\overline{y}_g)\,(ŷ_{ig}-\overline{ŷ}_g)}"
            r"{\sqrt{\sum\,(y_{ig}-\overline{y}_g)^2}\ \sqrt{\sum\,(ŷ_{ig}-\overline{ŷ}_g)^2}}$", 0.115)],
          "Sums over patients i.  y measured, ŷ predicted expression (pooled out-of-fold).\n"
          "One r per gene: how well the model ranks patients for that gene.")

    panel(fig, R0, R1, top, "2   Permutation test",
          [(r"$p_g = \dfrac{1 + \#\{\,b : r_g^{(b)} \geq r_g\,\}}{1 + B}$", 0.115)],
          r"$r_g^{(b)}$: r after shuffling the patients within each CV fold, b = 1 … B." "\n"
          "One-sided, H₀: the prediction is no better than chance for gene g.")

    panel(fig, L0, L1, bot, "3   Holm–Šidák correction",
          [(r"$p_{(1)} \leq p_{(2)} \leq \cdots \leq p_{(m)}$", 0.075),
           (r"$\alpha_k = 1 - (1-\alpha)^{1/(m-k+1)}$", 0.155)],
          r"Sort the m p-values; reject k = 1, 2, … while $p_{(k)} \leq \alpha_k$," "\n"
          "stop at the first that fails. Controls the family-wise error at α.")

    r_ours = r_threshold(117, 1765, df_lost=6)
    r_he = r_threshold(1046, 30839, df_lost=2)
    panel(fig, R0, R1, bot, "4   t-test: r needed for significance",
          [(r"$t = r\,\sqrt{\dfrac{\nu}{1-r^2}}\qquad r^* = \dfrac{t^*}{\sqrt{\nu + t^{*2}}}$", 0.115)],
          r"$t^*$: one-sided $t_\nu$ quantile at the first Holm–Šidák level $1-(1-\alpha)^{1/m}$;" "\n"
          "ν = n − 6 for our pooled 5-fold predictions, n − 2 for HE2RNA.\n"
          f"Ours: n = 117, m = 1,765  →  r* ≈ {r_ours:.2f}\n"
          f"HE2RNA: n = 1,046, m = 30,839  →  r* ≈ {r_he:.2f}")

    save(fig, args.out)


if __name__ == "__main__":
    main()
