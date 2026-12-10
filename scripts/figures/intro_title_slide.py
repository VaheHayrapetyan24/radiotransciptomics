"""
Slide 1: title slide. Thesis title, one-line description, student and supervisors. A short
rule in the three data-source hues (CT blue, clinical orange, RNA-seq green) under the title.

    uv run python -m scripts.figures.intro_title_slide

The AUA logo is read from --logo (default presentation/assets/aua_logo.png, a PNG with a
transparent or white background) and placed top right, its top aligned with the
university line. Without the file the slide is drawn without it and a warning is printed.

Writes outputs/intro_title_slide.png and .svg. Style: scripts/figures/style.py.
"""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt

from scripts.figures.style import COLOR, MARGIN_X, SIZE, SLIDE_H_IN, SLIDE_W_IN, new_slide, save

X = MARGIN_X + 0.03


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default="outputs/intro_title_slide")
    ap.add_argument("--logo", default="presentation/assets/aua_logo.png")
    ap.add_argument("--logo-height", type=float, default=0.13, help="logo height as a fraction of the slide height")
    args = ap.parse_args()

    fig = new_slide()
    fig.text(X, 0.80, "CAPSTONE THESIS", fontsize=10, weight="bold",
             color=COLOR["text2"], va="center")
    fig.text(X, 0.635, "Cross-Modality Radiotranscriptomic Translation\nvia Transformer Architectures",
             fontsize=30, weight="bold", va="center", linespacing=1.15)

    # three-hue rule: CT + clinical -> RNA-seq
    x = X
    for key, w in [("ct", 0.09), ("clinical", 0.09), ("rna", 0.09)]:
        fig.add_artist(plt.Line2D([x, x + w - 0.004], [0.47] * 2, color=COLOR[key], lw=5, solid_capstyle="butt",
                                  transform=fig.transFigure))
        x += w

    fig.text(X, 0.395, "Predicting tumor gene expression in non-small cell lung cancer\nfrom routine CT and clinical data",
             fontsize=15, color=COLOR["text2"], va="top", linespacing=1.3)

    fig.text(X, 0.20, "Vahe Hayrapetyan", fontsize=15, weight="bold", va="center")
    fig.text(X, 0.15, "Student", fontsize=SIZE["subtitle"], color=COLOR["text2"], va="center")
    sx = 0.50
    fig.text(sx, 0.20, "Dr. Eleftherios Trivizakis  ·  Dr. Kostas Marias  ·  Dr. Aram Hajian", fontsize=13,
             va="center")
    fig.text(sx, 0.15, "Supervisors", fontsize=SIZE["subtitle"], color=COLOR["text2"], va="center")

    logo = Path(args.logo)
    if logo.is_file():
        img = plt.imread(logo)
        h = args.logo_height
        w = h * (img.shape[1] / img.shape[0]) * SLIDE_H_IN / SLIDE_W_IN
        top_y = 0.885
        ax = fig.add_axes([1 - MARGIN_X - 0.03 - w, top_y - h, w, h])
        ax.imshow(img, interpolation="none")  # "none": embed the original pixels in the SVG, no resampling
        ax.axis("off")
    else:
        print(f"warning: no logo at {logo}, drawing the slide without it")

    save(fig, args.out)


if __name__ == "__main__":
    main()
