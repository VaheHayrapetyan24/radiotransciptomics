"""
Slide 4: the research fields that link imaging and molecular data. Imaging side (radiomics),
molecular side (transcriptomics), and the bridge between them: radiogenomics, with
radiotranscriptomics inside it (where this thesis sits).

Definitions as in the thesis literature review; sources Lambin et al. 2012, Wang et al. 2009,
Bodalal et al. 2019, Katrib et al. 2016.

    uv run python -m scripts.figures.intro_fields_slide

Writes outputs/intro_fields_slide.png and .svg. Style: scripts/figures/style.py.
"""

import argparse

from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

from scripts.figures.diagram import ASPECT
from scripts.figures.intro import DETAIL, LEAD, sources
from scripts.figures.style import COLOR, MARGIN_X, SIZE, new_slide, save, slide_title


def rbox(fig, x, y, w, h, edge, fill="white", lw=1.6):
    fig.add_artist(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=0.01", fc=fill, ec=edge, lw=lw,
                                  transform=fig.transFigure, mutation_aspect=ASPECT))


def field(fig, x, y, group, name, text, size=LEAD + 3):
    """Group label, field name, grey definition, top-left at (x, y)."""
    fig.text(x, y, group, fontsize=SIZE["group"] + 1, weight="bold", color=COLOR["text2"], va="top")
    fig.text(x, y - 0.045, name, fontsize=size, weight="bold", va="top")
    fig.text(x, y - 0.115, text, fontsize=DETAIL, color=COLOR["text2"], va="top", linespacing=1.35)


def double_arrow(fig, x0, x1, y):
    fig.add_artist(FancyArrowPatch((x0, y), (x1, y), arrowstyle="<|-|>", mutation_scale=12, color=COLOR["text2"],
                                   lw=1.4, transform=fig.transFigure))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default="outputs/intro_fields_slide")
    ap.add_argument("--no-title", action="store_true")
    args = ap.parse_args()

    fig = new_slide()
    top = slide_title(fig, "Looking for an alternative",
                      "Can we learn about gene expression inside the tumor without tissue? Whole research fields study this.",
                      show=not args.no_title)

    by, bh = 0.30, 0.42  # box row
    sw = 0.25  # side box width
    lx, rx = MARGIN_X, 1 - MARGIN_X - sw
    rbox(fig, lx, by, sw, bh, COLOR["ct"])
    field(fig, lx + 0.02, by + bh - 0.035, "IMAGING", "Radiomics",
          "Extracts quantitative\nfeatures from medical\nimages (shape, texture,\nintensity)")
    rbox(fig, rx, by, sw, bh, COLOR["rna"])
    field(fig, rx + 0.02, by + bh - 0.035, "MOLECULAR", "Transcriptomics",
          "Studies the transcriptome:\nall RNA transcripts in a\ntissue at a given time,\nmeasured by RNA-seq")

    # bridge: radiogenomics containing radiotranscriptomics
    mx0, mx1 = lx + sw + 0.06, rx - 0.06
    rbox(fig, mx0, by, mx1 - mx0, bh, "#9a9a9a", lw=1.2)
    field(fig, mx0 + 0.02, by + bh - 0.035, "LINKS THE TWO", "Radiogenomics",
          "Relates imaging characteristics\nto molecular data")
    ix0, iy, ih = mx0 + 0.015, by + 0.02, 0.16
    rbox(fig, ix0, iy, mx1 - mx0 - 0.03, ih, COLOR["text"], fill=COLOR["track"], lw=1.8)
    fig.text(ix0 + 0.015, iy + ih - 0.025, "Radiotranscriptomics", fontsize=LEAD + 1, weight="bold", va="top")
    fig.text(ix0 + 0.015, iy + ih - 0.075, "Links imaging to the transcriptome to\ncharacterize tumor biology non-invasively",
             fontsize=DETAIL - 0.5, color=COLOR["text2"], va="top", linespacing=1.35)
    fig.text(mx1 - 0.015 - 0.015, iy + ih - 0.028, "THIS THESIS", fontsize=SIZE["group"] + 1, weight="bold",
             ha="right", va="top", color=COLOR["text2"])

    ay = by + bh * 0.55
    double_arrow(fig, lx + sw + 0.008, mx0 - 0.008, ay)
    double_arrow(fig, mx1 + 0.008, rx - 0.008, ay)

    fig.text(MARGIN_X, 0.165, "Goal: predict the tumor's gene expression from data that every patient already has: CT and clinical information.",
             fontsize=LEAD, va="center")

    sources(fig, "Sources: Lambin et al. 2012, Eur J Cancer  ·  Wang et al. 2009, Nat Rev Genet  ·  "
                 "Bodalal et al. 2019, Abdom Radiol  ·  Katrib et al. 2016, Quant Biol")
    save(fig, args.out)


if __name__ == "__main__":
    main()
