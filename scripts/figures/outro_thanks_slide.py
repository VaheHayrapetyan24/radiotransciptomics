"""
Closing slide: "Thank you" and "Questions?", the three-hue rule of the title slide, the student
and supervisors, and the AUA logo top right (same placement as slide 1).

    uv run python -m scripts.figures.outro_thanks_slide

Writes outputs/outro_thanks_slide.png and .svg. Style: scripts/figures/style.py.
"""

import argparse

import matplotlib.pyplot as plt

from scripts.figures.intro import logo
from scripts.figures.style import COLOR, MARGIN_X, SIZE, new_slide, save

X = MARGIN_X + 0.03


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default="outputs/outro_thanks_slide")
    ap.add_argument("--logo", default="presentation/assets/aua_logo.png")
    args = ap.parse_args()

    fig = new_slide()
    fig.text(X, 0.60, "Thank you", fontsize=54, weight="bold", va="center")

    x = X
    for key in ("ct", "clinical", "rna"):
        fig.add_artist(plt.Line2D([x, x + 0.086], [0.465] * 2, color=COLOR[key], lw=5, solid_capstyle="butt",
                                  transform=fig.transFigure))
        x += 0.09

    fig.text(X, 0.375, "Questions?", fontsize=22, color=COLOR["text2"], va="center")

    fig.text(X, 0.20, "Vahe Hayrapetyan", fontsize=15, weight="bold", va="center")
    fig.text(X, 0.15, "Student", fontsize=SIZE["subtitle"], color=COLOR["text2"], va="center")
    sx = 0.50
    fig.text(sx, 0.20, "Dr. Eleftherios Trivizakis  ·  Dr. Kostas Marias  ·  Dr. Aram Hajian", fontsize=13,
             va="center")
    fig.text(sx, 0.15, "Supervisors", fontsize=SIZE["subtitle"], color=COLOR["text2"], va="center")

    logo(fig, args.logo)
    save(fig, args.out)


if __name__ == "__main__":
    main()
