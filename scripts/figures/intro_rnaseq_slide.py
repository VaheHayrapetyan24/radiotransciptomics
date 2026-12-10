"""
Slide 5: what RNA sequencing is. Top: DNA -> RNA -> protein, with RNA marked as what RNA-seq
measures. Middle: the RNA-seq steps from tumor tissue to a genes x patients table. Bottom: why
expression helps with prognosis and treatment.

    uv run python -m scripts.figures.intro_rnaseq_slide

Writes outputs/intro_rnaseq_slide.png and .svg. Style: scripts/figures/style.py.
"""

import argparse

from scripts.figures.diagram import KINDS, arrow, box
from scripts.figures.intro import DETAIL, LEAD, sources
from scripts.figures.style import COLOR, MARGIN_X, SIZE, new_slide, save, section_heading, slide_title

KINDS["rna_hi"] = (COLOR["rna"], "#e6f3e8", 1.8, "-")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default="outputs/intro_rnaseq_slide")
    ap.add_argument("--no-title", action="store_true")
    args = ap.parse_args()

    fig = new_slide()
    top = slide_title(fig, "What is RNA sequencing?",
                      "It measures how active each gene is in a tissue sample (its expression)",
                      show=not args.no_title)

    # ---- central dogma ----
    y0, h = top - 0.11, 0.095
    bw, gap = 0.13, 0.115
    x = MARGIN_X
    items = [("DNA", "the genes", "data"), ("RNA", "copies of active genes", "rna_hi"), ("Protein", "does the work", "data")]
    xs = []
    for i, (t, d, k) in enumerate(items):
        box(fig, x, y0, bw, h, t, d, kind=k, center=True, title_size=LEAD)
        xs.append(x)
        x += bw + gap
    for i, lab in enumerate(["transcription", "translation"]):
        a0 = xs[i] + bw + 0.008
        arrow(fig, (a0, y0 + h / 2), (xs[i + 1] - 0.008, y0 + h / 2))
        fig.text((a0 + xs[i + 1]) / 2, y0 + h / 2 + 0.025, lab, fontsize=SIZE["caption"], color=COLOR["text2"],
                 ha="center", style="italic")
    fig.text(xs[1] + bw / 2, y0 - 0.02, "▲ RNA-seq counts these", fontsize=SIZE["caption"] + 1, weight="bold",
             color=COLOR["rna"], ha="center", va="top")
    tx = xs[2] + bw + 0.045
    fig.text(tx, y0 + h / 2, "A gene that is switched on is copied into\nmany RNA molecules. Counting them gives\n"
             "the gene's expression level.", fontsize=DETAIL, va="center", linespacing=1.35)

    # ---- steps ----
    sy = 0.55
    section_heading(fig, MARGIN_X, 1 - MARGIN_X, sy, "From tumor to expression table", COLOR["rna"])
    steps = [("Tumor tissue", "from surgery\nor biopsy"),
             ("Extract RNA", "and cut it into\nshort fragments"),
             ("Sequence", "millions of short\nfragments (reads)"),
             ("Map and count", "match each read to a\ngene, count per gene"),
             ("Expression table", "≈ 20,000 genes\nper tumor")]
    n = len(steps)
    sgap = 0.035
    sw = (1 - 2 * MARGIN_X - (n - 1) * sgap) / n
    sh, sy0 = 0.13, sy - 0.19
    for i, (t, d) in enumerate(steps):
        sx = MARGIN_X + i * (sw + sgap)
        box(fig, sx, sy0, sw, sh, t, d, kind="rna_hi" if i == n - 1 else "data", center=True, title_size=LEAD - 1,
            detail_size=DETAIL - 1)
        if i:
            arrow(fig, (sx - sgap + 0.006, sy0 + sh / 2), (sx - 0.006, sy0 + sh / 2))

    # ---- why ----
    wy = 0.255
    fig.text(MARGIN_X, wy, "WHY IT HELPS", fontsize=SIZE["group"] + 1, weight="bold", color=COLOR["text2"], va="center")
    why = [("Subtypes", "separates histological and molecular subtypes"),
           ("Prognosis", "expression signatures relate to survival and recurrence"),
           ("Treatment", "shows activity of drug-targeted pathways and of the immune response")]
    for i, (lead, txt) in enumerate(why):
        y = wy - 0.048 - i * 0.04
        fig.text(MARGIN_X, y, lead, fontsize=DETAIL, weight="bold", va="center")
        fig.text(MARGIN_X + 0.1, y, txt, fontsize=DETAIL, va="center")

    sources(fig, "Source: Wang et al. 2009, RNA-Seq: a revolutionary tool for transcriptomics, Nat Rev Genet")
    save(fig, args.out)


if __name__ == "__main__":
    main()
