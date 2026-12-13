"""
Slide figure: Models: Low-rank Baseline, step 2. The model diagram and how it works.

Redrawn from paper/figures/baseline_preop.tex (scripts/baseline.py model "gse_pca",
utils/residual.py LowRankRidge): 57 pre-operative features (5 demographics + 52 semantic CT) -> one
ridge regression per gene axis
(penalty by leave-one-out) -> 20 axis scores -> x W^T -> predicted expression of all genes.
W comes from step 1 (models_baseline_axes_slide) and is fixed. No results on this slide.

    uv run python -m scripts.figures.models_baseline_model_slide

Writes outputs/models_baseline_model_slide.png and .svg. Style: scripts/figures/style.py.
"""

import argparse

import matplotlib.pyplot as plt
from matplotlib.patches import Ellipse, FancyArrowPatch, FancyBboxPatch

from scripts.figures.style import COLOR, MARGIN_X, SIZE, new_slide, save, section_heading, slide_title

ASPECT = 11.02 / 6.2
GREY, DARK = "#9a9a9a", COLOR["text"]


def box(fig, x, y, w, h, title, detail, edge, fill="white", lw=1.2):
    fig.add_artist(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=0.008", fc=fill, ec=edge, lw=lw,
                                  transform=fig.transFigure, mutation_aspect=ASPECT))
    fig.text(x + 0.012, y + h - 0.02, title, fontsize=SIZE["body"] + 0.5, weight="bold", va="top")
    fig.text(x + 0.012, y + h - 0.062, detail, fontsize=SIZE["caption"], color=COLOR["text2"], va="top",
             linespacing=1.35)


def arrow(fig, p0, p1, connection="arc3"):
    fig.add_artist(FancyArrowPatch(p0, p1, arrowstyle="-|>", mutation_scale=9, color=COLOR["text2"], lw=1.2,
                                   connectionstyle=connection, transform=fig.transFigure))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default="outputs/models_baseline_model_slide")
    ap.add_argument("--no-title", action="store_true", help="leave out the title and subtitle")
    args = ap.parse_args()

    fig = new_slide()
    top = slide_title(fig, "Models: Low-rank Baseline",
                      "Step 2: predict a patient's position on the 20 axes from demographics and semantic CT",
                      show=not args.no_title, underline=COLOR["m_baseline"])
    L0, R1 = MARGIN_X, 1 - MARGIN_X
    section_heading(fig, L0, R1, top - 0.005, "Model", COLOR["clinical"])

    # ---------- diagram, row 1 ----------
    h, y = 0.2, top - 0.28
    cy = y + h / 2
    xs = {"x": (L0, 0.2), "ridge": (0.27, 0.215), "s": (0.535, 0.12), "y": (0.76, 0.21)}
    box(fig, *xs["x"][:1], y, xs["x"][1], h, "Features x",
        "57 per patient, all pre-operative:\n5 demographics: age, sex, smoking\n52 semantic CT, read by radiologists:\nnodule, location, findings, emphysema", GREY)
    box(fig, xs["ridge"][0], y, xs["ridge"][1], h, "Ridge regression per axis",
        "20 separate linear models\n" r"$ŝ_j = \beta_j^{\top} x + b_j$" "\npenalty chosen by leave-one-out\non the training patients",
        DARK, fill=COLOR["track"], lw=1.6)
    box(fig, xs["s"][0], y, xs["s"][1], h, "Axis scores ŝ",
        "20 numbers:\nthe patient's\nposition on\neach axis", GREY)
    box(fig, xs["y"][0], y, xs["y"][1], h, "Predicted expression ŷ",
        r"$ŷ = W^{\top} ŝ$" "\nall G genes of the fold\n(≈ 2,000)", GREY)
    mx, rx = 0.705, 0.02
    ry = rx * ASPECT
    fig.add_artist(Ellipse((mx, cy), 2 * rx, 2 * ry, transform=fig.transFigure, fc="white", ec=COLOR["text2"], lw=1.2))
    fig.text(mx, cy, "×", fontsize=16, ha="center", va="center")
    arrow(fig, (xs["x"][0] + xs["x"][1], cy), (xs["ridge"][0], cy))
    arrow(fig, (xs["ridge"][0] + xs["ridge"][1], cy), (xs["s"][0], cy))
    arrow(fig, (xs["s"][0] + xs["s"][1], cy), (mx - rx, cy))
    arrow(fig, (mx + rx, cy), (xs["y"][0], cy))

    # ---------- diagram, row 2: fixed gene axes ----------
    wy, wh = y - 0.2, 0.13
    wx, ww = 0.535, 0.12
    box(fig, wx, wy, ww, wh, "Gene axes W", "20 × G, fixed\n(from step 1)", COLOR["rna"], lw=1.6)
    arrow(fig, (wx + ww, wy + wh / 2), (mx, cy - ry), connection="angle,angleA=0,angleB=90,rad=0")
    fig.text(mx + 0.008, wy + wh / 2 + 0.03, r"$W^{\top}$", fontsize=SIZE["caption"], color=COLOR["text2"])

    # legend
    lx, ly = 0.76, wy + 0.085
    for i, (ec, fc, lw, lab) in enumerate([(GREY, "white", 1.2, "input / output"),
                                            (DARK, COLOR["track"], 1.6, "trained on GSE103584"),
                                            (COLOR["rna"], "white", 1.6, "fixed, PCA of the training\nexpression (step 1)")]):
        yy = ly - i * 0.04
        fig.add_artist(FancyBboxPatch((lx, yy - 0.012), 0.025, 0.024, boxstyle="round,pad=0,rounding_size=0.004",
                                      fc=fc, ec=ec, lw=lw, transform=fig.transFigure, mutation_aspect=ASPECT))
        fig.text(lx + 0.035, yy, lab, fontsize=SIZE["caption"], va="center")

    # ---------- how it works ----------
    hy = wy - 0.07
    section_heading(fig, L0, R1, hy, "How it works", COLOR["clinical"])
    items = [
        ("Not gene by gene.",
         "The model predicts 20 axis scores and maps them back to every gene through the fixed gene axes."),
        ("Very few parameters.",
         "Only 20 × (57 + 1) = 1,160 weights are learned, from about 94 training patients per fold."),
        ("A known method.",
         "Reduced-rank regression with the gene axes chosen in advance by PCA, i.e. the linear part\n"
         "of the metagene approach of Gevaert et al. 2012 and Zhou et al. 2018."),
    ]
    yy = hy - 0.05
    for head, body in items:
        fig.text(L0, yy, "•", fontsize=SIZE["body"], va="top")
        fig.text(L0 + 0.015, yy, head, fontsize=SIZE["body"], weight="bold", va="top")
        fig.text(L0 + 0.19, yy, body, fontsize=SIZE["body"], va="top", linespacing=1.35)
        yy -= 0.045 * (body.count("\n") + 1) + 0.012

    save(fig, args.out)


if __name__ == "__main__":
    main()
