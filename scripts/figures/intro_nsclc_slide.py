"""
Slide 2: non-small cell lung cancer in numbers. Three big numbers (GLOBOCAN 2022 cases and
deaths, NSCLC share), a 100% bar NSCLC vs SCLC, and the line that leads to slide 3.

Numbers as in the thesis introduction: Bray et al. 2024 (GLOBOCAN 2022), WHO lung cancer fact
sheet, Herbst et al. 2018.

    uv run python -m scripts.figures.intro_nsclc_slide

Writes outputs/intro_nsclc_slide.png and .svg. Style: scripts/figures/style.py.
"""

import argparse

from matplotlib.patches import FancyBboxPatch

from scripts.figures.diagram import ASPECT
from scripts.figures.intro import DETAIL, LEAD, big_number, sources
from scripts.figures.style import COLOR, MARGIN_X, SIZE, new_slide, save, slide_title


def bar_segment(fig, x, y, w, h, color):
    fig.add_artist(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=0.004", fc=color, ec="none",
                                  transform=fig.transFigure, mutation_aspect=ASPECT))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default="outputs/intro_nsclc_slide")
    ap.add_argument("--no-title", action="store_true")
    args = ap.parse_args()

    fig = new_slide()
    top = slide_title(fig, "Non-small cell lung cancer",
                      "Lung cancer is the most frequently diagnosed cancer and the leading cause of cancer death worldwide",
                      show=not args.no_title)

    y = top - 0.03
    cols = [MARGIN_X, 0.36, 0.69]
    big_number(fig, cols[0], y, "2.5 million", "new lung cancer cases\nworldwide in 2022")
    big_number(fig, cols[1], y, "1.8 million", "deaths from lung cancer\nin 2022")
    big_number(fig, cols[2], y, "≈ 1 in 5", "cancer deaths worldwide\nis from lung cancer")

    # NSCLC vs SCLC bar
    by, bh = 0.38, 0.075
    x0, x1 = MARGIN_X, 1 - MARGIN_X
    w = x1 - x0
    gap = 0.004
    bar_segment(fig, x0, by, 0.85 * w - gap / 2, bh, COLOR["text"])
    bar_segment(fig, x0 + 0.85 * w + gap / 2, by, 0.15 * w - gap / 2, bh, "#c8c8c8")
    fig.text(x0 + 0.015, by + bh / 2, "Non-small cell lung cancer (NSCLC)  ≈ 85%", fontsize=LEAD, weight="bold",
             color="white", va="center")
    fig.text(x0 + 0.85 * w + 0.012, by + bh / 2, "Small cell  ≈ 15%", fontsize=DETAIL, va="center")
    fig.text(x0, by + bh + 0.025, "TYPES OF LUNG CANCER", fontsize=SIZE["group"] + 1, weight="bold",
             color=COLOR["text2"], va="bottom")
    fig.text(x0, by - 0.035, "Main NSCLC subtypes: adenocarcinoma and squamous cell carcinoma",
             fontsize=DETAIL, color=COLOR["text2"], va="top")

    fig.text(x0, 0.19, "Targeted drugs have improved treatment, but choosing the right one for each patient is still hard.",
             fontsize=LEAD, va="center")

    sources(fig, "Sources: Bray et al. 2024, GLOBOCAN 2022 (CA Cancer J Clin)  ·  WHO, Lung cancer fact sheet  ·  "
                 "Herbst et al. 2018, Nature")
    save(fig, args.out)


if __name__ == "__main__":
    main()
