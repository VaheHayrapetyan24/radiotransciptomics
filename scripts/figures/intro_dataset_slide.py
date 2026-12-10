"""
Slide 6: the NSCLC Radiogenomics dataset. Left: what the collection contains, one row per data
type with a marker in its data-source hue. Right: patient counts from the whole collection to
the modelling cohort (211 -> 130 with RNA-seq -> 117), bar length proportional to the count.

Counts from Bakr et al. 2018 and the thesis (Materials and Methods, "The main dataset").

    uv run python -m scripts.figures.intro_dataset_slide

Writes outputs/intro_dataset_slide.png and .svg. Style: scripts/figures/style.py.
"""

import argparse

from matplotlib.patches import FancyBboxPatch

from scripts.figures.diagram import ASPECT
from scripts.figures.intro import DETAIL, LEAD, point, sources
from scripts.figures.style import COLOR, MARGIN_X, SIZE, new_slide, save, section_heading, slide_title

CONTENTS = [
    ("ct", "CT scans", "pre-surgery chest CT (DICOM), PET/CT for a subset"),
    ("ct", "Tumor segmentations + semantic annotations", "tumor masks, and features scored by radiologists (AIM)"),
    ("clinical", "Clinical data", "age, sex, smoking, histology, grade, TNM stage,\nrecurrence and survival"),
    ("clinical", "Mutation status", "EGFR, KRAS, ALK"),
    ("rna", "Tumor RNA-seq", "tissue from surgery, 22,126 genes (GEO GSE103584)"),
]

FUNNEL = [
    (211, "subjects in the collection", "#9a9a9a"),
    (130, "with tumor RNA-seq (all also have CT)", COLOR["rna"]),
    (117, "modelling cohort: RNA-seq + CT + tumor annotation,\nno missing features (13 excluded)", COLOR["text"]),
]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default="outputs/intro_dataset_slide")
    ap.add_argument("--no-title", action="store_true")
    args = ap.parse_args()

    fig = new_slide()
    top = slide_title(fig, "The NSCLC Radiogenomics dataset",
                      "Public cohort of NSCLC patients with CT, clinical data and tumor RNA-seq (Bakr et al. 2018)",
                      show=not args.no_title)

    lx0, lx1, rx0, rx1 = MARGIN_X, 0.50, 0.56, 1 - MARGIN_X
    hy = top - 0.005
    section_heading(fig, lx0, lx1, hy, "What it contains", COLOR["text2"])
    section_heading(fig, rx0, rx1, hy, "Patients", COLOR["text2"])

    y = hy - 0.06
    for key, lead, detail in CONTENTS:
        y = point(fig, lx0 + 0.025, y, lead, detail, marker=COLOR[key], line=0.044) + 0.0

    # funnel
    y = hy - 0.075
    full = rx1 - rx0
    bh = 0.06
    for n, label, color in FUNNEL:
        w = full * n / FUNNEL[0][0]
        fig.add_artist(FancyBboxPatch((rx0, y - bh), w, bh, boxstyle="round,pad=0,rounding_size=0.004", fc=color,
                                      ec="none", transform=fig.transFigure, mutation_aspect=ASPECT))
        fig.text(rx0 + 0.012, y - bh / 2, f"{n}", fontsize=LEAD + 3, weight="bold", color="white", va="center")
        fig.text(rx0, y - bh - 0.018, label, fontsize=DETAIL, va="top", linespacing=1.3)
        y -= bh + 0.06 + 0.04 * label.count("\n")

    fig.text(rx0, 0.135, "The next slides show this cohort's features\nand one example patient (R01-003).",
             fontsize=DETAIL, color=COLOR["text2"], va="center", linespacing=1.35)

    sources(fig, "Source: Bakr et al. 2018, A radiogenomic dataset of non-small cell lung cancer, Sci Data  ·  "
                 "data: TCIA (NSCLC Radiogenomics), GEO (GSE103584)")
    save(fig, args.out)


if __name__ == "__main__":
    main()
