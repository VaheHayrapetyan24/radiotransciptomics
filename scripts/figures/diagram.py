"""
Box-and-arrow helpers for model diagrams on slides, in figure coordinates (0..1).

Box kinds (also used by legend()):
  data      grey outline                     inputs, intermediate values, outputs
  clinical  orange outline                   clinical input
  ct        blue outline                     CT input
  trained   dark outline, light grey fill    trained on GSE103584
  frozen_ct / frozen_rna                     pretrained then frozen, outline in the source hue + light tint
  pretrain  dark outline, light grey fill    trained during a pretraining task
  fixed     dark outline, white fill         fitted beforehand, then fixed (e.g. the clinical baseline)
  loss      dashed grey outline              loss terms

Text uses the deck font. Avoid characters Liberation Sans lacks (ℝ, ∈, ⊙, ⊤, superscript minus);
write those with mathtext ($...$), and never use \\hat in mathtext: it is written to the SVG as a
stand-alone combining accent that Impress shows as a dotted circle. Use ŷ ŝ ẑ instead.
"""

from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

from scripts.figures.style import COLOR, SIZE, SLIDE_H_IN, SLIDE_W_IN

ASPECT = SLIDE_W_IN / SLIDE_H_IN

KINDS = {
    #            edge                 fill         lw   linestyle
    "data": ("#9a9a9a", "white", 1.2, "-"),
    "clinical": (COLOR["clinical"], "white", 1.4, "-"),
    "ct": (COLOR["ct"], "white", 1.4, "-"),
    "trained": (COLOR["text"], COLOR["track"], 1.5, "-"),
    "pretrain": (COLOR["text"], COLOR["track"], 1.5, "-"),
    "frozen_ct": (COLOR["ct"], "#eaf2fc", 1.6, "-"),
    "frozen_rna": (COLOR["rna"], "#e6f3e8", 1.6, "-"),
    "fixed": (COLOR["text"], "white", 1.5, "-"),
    "loss": ("#7a7a7a", "white", 1.2, (0, (3, 2))),
}

LEGEND_LABELS = {
    "data": "data",
    "trained": "trained on GSE103584",
    "pretrain": "trained in this pretraining",
    "frozen_ct": "pretrained on CT, frozen",
    "frozen_rna": "pretrained on TCGA, frozen",
    "fixed": "fitted beforehand, fixed",
    "loss": "loss",
}


def box(fig, x, y, w, h, title, detail=None, kind="data", center=False, title_size=None, detail_size=None,
        pad=0.01):
    """Rounded box with a bold title and an optional grey detail text under it. (x, y) is the lower left."""
    edge, fill, lw, ls = KINDS[kind]
    fig.add_artist(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=0.007", fc=fill, ec=edge, lw=lw,
                                  ls=ls, transform=fig.transFigure, mutation_aspect=ASPECT))
    ts = title_size or SIZE["body"]
    ds = detail_size or SIZE["caption"]
    if center:
        cx = x + w / 2
        if detail:
            fig.text(cx, y + h * 0.62, title, fontsize=ts, weight="bold", ha="center", va="center")
            fig.text(cx, y + h * 0.3, detail, fontsize=ds, color=COLOR["text2"], ha="center", va="center",
                     linespacing=1.25)
        else:
            fig.text(cx, y + h / 2, title, fontsize=ts, weight="bold", ha="center", va="center")
    else:
        fig.text(x + pad, y + h - 0.016, title, fontsize=ts, weight="bold", va="top")
        if detail:
            fig.text(x + pad, y + h - 0.016 - 0.034 * ts / SIZE["body"], detail, fontsize=ds, color=COLOR["text2"],
                     va="top", linespacing=1.3)


def arrow(fig, p0, p1, dashed=False, connection="arc3", label=None, label_offset=(0.006, 0)):
    fig.add_artist(FancyArrowPatch(p0, p1, arrowstyle="-|>", mutation_scale=8, color=COLOR["text2"], lw=1.1,
                                   ls=(0, (3, 2)) if dashed else "-", connectionstyle=connection,
                                   transform=fig.transFigure))
    if label:
        mx, my = (p0[0] + p1[0]) / 2 + label_offset[0], (p0[1] + p1[1]) / 2 + label_offset[1]
        fig.text(mx, my, label, fontsize=SIZE["tick"] + 0.5, color=COLOR["text2"], va="center", style="italic")


def legend(fig, x, y, kinds, gap=0.17, labels=None):
    """One row of small box swatches with labels, starting at (x, y) = left edge, vertical centre."""
    labels = labels or {}
    for kind in kinds:
        edge, fill, lw, ls = KINDS[kind]
        fig.add_artist(FancyBboxPatch((x, y - 0.011), 0.022, 0.022, boxstyle="round,pad=0,rounding_size=0.004",
                                      fc=fill, ec=edge, lw=lw, ls=ls, transform=fig.transFigure,
                                      mutation_aspect=ASPECT))
        fig.text(x + 0.03, y, labels.get(kind, LEGEND_LABELS[kind]), fontsize=SIZE["caption"], va="center")
        x += gap


def stat(fig, x, y, big, label, sub=None, size=20):
    """Big number with a label under it (and an optional grey sub-label)."""
    fig.text(x, y, big, fontsize=size, weight="bold", va="top")
    fig.text(x, y - 0.065, label, fontsize=SIZE["body"], va="top")
    if sub:
        fig.text(x, y - 0.1, sub, fontsize=SIZE["caption"], color=COLOR["text2"], va="top", linespacing=1.3)


def facts(fig, x, y, rows, value_dx=0.12, line=0.036):
    """Label / value rows (label grey, value dark). Returns the y under the last row."""
    for label, value in rows:
        fig.text(x, y, label, fontsize=SIZE["body"], color=COLOR["text2"], va="top")
        fig.text(x + value_dx, y, value, fontsize=SIZE["body"], va="top", linespacing=1.3)
        y -= line * (value.count("\n") + 1) + 0.008
    return y
