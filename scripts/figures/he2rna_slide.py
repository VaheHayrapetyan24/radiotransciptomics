"""
Slide figure: HE2RNA (Schmauch et al., Nature Communications 2020), the related work that
predicts tumor RNA-seq from H&E whole-slide images.

Left: the architecture (ResNet-50 tile features -> per-tile MLP -> top-k aggregation) and the
TCGA results (average over 28 cancer types and lung), with how significance was decided.
Right: their Fig. 5d (H&E slide next to the per-tile predicted MKI67 map), and the
strength / limitation of using histology.

Facts are from the paper's Methods and Results; the same numbers are in the thesis
(paper/main_revised copy.tex, related work and the HE2RNA comparison).

The figure panel is cropped from presentation/assets/he2rna_fig5.png (CC BY 4.0, downloaded
from the article); the panel letter "d" is removed. The credit line on the slide says so.

    uv run python -m scripts.figures.he2rna_slide

Writes outputs/he2rna_slide.png and .svg. Style: scripts/figures/style.py.
"""

import argparse

import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
from PIL import Image

from scripts.figures.style import COLOR, MARGIN_X, SIZE, new_slide, save, section_heading, slide_title

HIST = "#c2417a"  # H&E / histology hue, used only for this slide's section rules and boxes
PANEL = "presentation/assets/he2rna_fig5d.png"


def box(fig, x, y, w, h, title, detail, edge):
    fig.add_artist(
        FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=0.008", fc="white", ec=edge, lw=1.2,
                       transform=fig.transFigure, mutation_aspect=11.02 / 6.2)
    )
    fig.text(x + 0.01, y + h - 0.022, title, fontsize=SIZE["body"], weight="bold", va="top")
    fig.text(x + 0.01, y + 0.018, detail, fontsize=SIZE["caption"], color=COLOR["text2"], va="bottom", linespacing=1.3)


def arrow(fig, x0, x1, y):
    fig.add_artist(FancyArrowPatch((x0, y), (x1, y), arrowstyle="-|>", mutation_scale=8, color=COLOR["text2"], lw=1.2,
                                   transform=fig.transFigure))


def stat(fig, x, y, big, label, sub):
    fig.text(x, y, big, fontsize=24, weight="bold", va="baseline")
    fig.text(x, y - 0.025, label, fontsize=SIZE["body"], va="top")
    fig.text(x, y - 0.065, sub, fontsize=SIZE["caption"], color=COLOR["text2"], va="top", linespacing=1.3)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default="outputs/he2rna_slide")
    ap.add_argument("--no-title", action="store_true", help="leave out the title and subtitle")
    args = ap.parse_args()

    fig = new_slide()
    top = slide_title(
        fig,
        "HE2RNA: Gene expression from histology",
        "Schmauch et al., Nature Communications 2020 · predicts tumor RNA-seq from H&E whole-slide images (TCGA, 28 cancer types)",
        show=not args.no_title,
    )
    L0, L1, R0, R1 = MARGIN_X, 0.475, 0.52, 1 - MARGIN_X

    # ---------- architecture ----------
    section_heading(fig, L0, L1, top - 0.005, "Architecture: an MLP over tiles", HIST)
    bw, gap, bh, by = 0.098, 0.016, 0.15, top - 0.215
    steps = [
        ("Slide", "H&E whole\nslide, up to\n8,000 tiles"),
        ("ResNet-50", "ImageNet-\npretrained\n2,048 feat./tile"),
        ("MLP", "same MLP on\nevery tile\n→ all genes"),
        ("Top-k mean", "per gene, mean\nof the k highest\ntiles → slide"),
    ]
    for i, (t, dsc) in enumerate(steps):
        x = L0 + i * (bw + gap)
        box(fig, x, by, bw, bh, t, dsc, COLOR["rna"] if i == 3 else HIST)
        if i:
            arrow(fig, x - gap + 0.002, x - 0.001, by + bh / 2)
    fig.text(L0, by - 0.03,
             "k is drawn at random in training (regularization); at inference the slide value is averaged over all k.",
             fontsize=SIZE["caption"], color=COLOR["text2"], va="top")

    # ---------- results ----------
    ry = by - 0.105
    section_heading(fig, L0, L1, ry, "Results on TCGA", HIST)
    sy = ry - 0.11
    stat(fig, L0, sy, "3,627", "genes per cancer type, on average", "28 cancer types\n8,725 patients")
    stat(fig, L0 + 0.225, sy, "15,391", "genes in lung (NSCLC)", "≈ 50% of 30,839 genes\n1,046 slides (LUAD + LUSC)\nr > 0.20 needed")
    fig.text(L0, sy - 0.2,
             "Significant = Pearson r per gene (5-fold CV) above that of the same network untrained,\n"
             "with Holm–Šidák correction, p < 0.05.",
             fontsize=SIZE["body"], va="top", linespacing=1.35)

    # ---------- figure panel ----------
    section_heading(fig, R0, R1, top - 0.005, "Predicted expression, tile by tile", HIST)
    img = Image.open(PANEL)
    w_in = (R1 - R0) * fig.get_figwidth()
    h_frac = w_in * img.height / img.width / fig.get_figheight()
    iy = top - 0.075 - h_frac
    ax = fig.add_axes([R0, iy, R1 - R0, h_frac])
    ax.imshow(img, interpolation="lanczos")
    ax.axis("off")
    fig.text(R0, top - 0.06, "H&E slide (T = tumor, N = non-tumor)", fontsize=SIZE["panel"], va="bottom")
    fig.text(R0 + 0.53 * (R1 - R0), top - 0.06, "Predicted MKI67 per tile", fontsize=SIZE["panel"], va="bottom")
    fig.text(R0, iy - 0.012,
             "Liver cancer. MKI67 marks proliferating cells. Colors are per-tile predictions, not attention.\n"
             "Image: Schmauch et al. 2020, Fig. 5d, CC BY 4.0 (cropped).",
             fontsize=SIZE["caption"], color=COLOR["text2"], va="top", linespacing=1.3)

    # ---------- strength / limitation ----------
    ky = iy - 0.115
    section_heading(fig, R0, R1, ky, "Why histology works, and the catch", HIST)
    items = [
        ("+", "Microscope-level detail of the sequenced tissue itself: cell types, immune\n"
              "cells and proliferation are visible, so specific genes (immune, T-cell,\n"
              "cell-cycle) are easier to predict."),
        ("−", "Still needs a tissue sample (biopsy or surgery). It does not remove the invasive step."),
    ]
    yy = ky - 0.045
    for sym, txt in items:
        fig.text(R0, yy, sym, fontsize=13, weight="bold", va="top")
        fig.text(R0 + 0.022, yy - 0.004, txt, fontsize=SIZE["body"], va="top", linespacing=1.35)
        yy -= 0.115

    save(fig, args.out)


if __name__ == "__main__":
    main()
