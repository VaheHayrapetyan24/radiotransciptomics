"""
Slide 3: why look at CT. Left: the tumor's molecular profile guides treatment but needs tissue
(an invasive procedure, one sample of a heterogeneous tumor). Right: CT is routine, has proven
value and sees the whole tumor. Bottom: the question of the thesis.

Facts and sources as in the thesis literature review (section "Non-small cell lung cancer").

    uv run python -m scripts.figures.intro_tissue_vs_ct_slide

Writes outputs/intro_tissue_vs_ct_slide.png and .svg. Style: scripts/figures/style.py.
"""

import argparse

from matplotlib.patches import FancyBboxPatch

from scripts.figures.diagram import ASPECT
from scripts.figures.intro import LEAD, point, sources
from scripts.figures.style import COLOR, MARGIN_X, new_slide, save, section_heading, slide_title


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default="outputs/intro_tissue_vs_ct_slide")
    ap.add_argument("--no-title", action="store_true")
    args = ap.parse_args()

    fig = new_slide()
    top = slide_title(fig, "The tumor's molecular profile needs tissue, CT does not",
                      "Molecular analysis guides prognosis and treatment, but it starts with an invasive procedure",
                      show=not args.no_title)

    lx0, lx1, rx0, rx1 = MARGIN_X, 0.48, 0.53, 1 - MARGIN_X
    hy = top - 0.005
    section_heading(fig, lx0, lx1, hy, "Tumor tissue → molecular analysis", COLOR["rna"])
    section_heading(fig, rx0, rx1, hy, "CT imaging", COLOR["ct"])

    y = hy - 0.06
    y = point(fig, lx0, y, "Guides treatment",
              "A targetable driver is found in ≈ 2/3 of lung adenocarcinomas;\n"
              "patients on a matched targeted drug lived longer")
    y = point(fig, lx0, y, "Needs an invasive procedure",
              "Needle biopsy: collapsed lung (pneumothorax) in ≈ 15%,\n"
              "chest tube needed in 6.6%. Not always possible")
    point(fig, lx0, y, "Sees one piece of the tumor",
          "Tumors are heterogeneous: a single sample\n"
          "can miss what happens in the rest of the tumor")

    y = hy - 0.06
    y = point(fig, rx0, y, "Routine",
              "Acquired for almost every patient, for diagnosis and staging")
    y = point(fig, rx0, y, "Proven value",
              "Low-dose CT screening reduced lung cancer\n"
              "mortality by 20% (National Lung Screening Trial)")
    point(fig, rx0, y, "Whole tumor, no extra procedure",
          "Every scan shows the entire tumor and its surroundings")

    # the question
    qy, qh = 0.10, 0.085
    fig.add_artist(FancyBboxPatch((lx0, qy), rx1 - lx0, qh, boxstyle="round,pad=0,rounding_size=0.008",
                                  fc=COLOR["track"], ec="none", transform=fig.transFigure, mutation_aspect=ASPECT))
    fig.text((lx0 + rx1) / 2, qy + qh / 2, "Can we read part of the tumor's gene expression from its CT?",
             fontsize=LEAD + 2, weight="bold", ha="center", va="center")

    sources(fig, "Sources: Kris et al. 2014, JAMA  ·  Wiener et al. 2011, Ann Intern Med  ·  "
                 "Jamal-Hanjani et al. 2017 (TRACERx), NEJM  ·  NLST Research Team 2011, NEJM")
    save(fig, args.out)


if __name__ == "__main__":
    main()
