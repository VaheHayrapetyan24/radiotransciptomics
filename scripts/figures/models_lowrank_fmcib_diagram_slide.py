"""
Slide figure: Models: FMCIB Low Rank, slide 2. The low-rank residual model, redrawn left to right from
paper/figures/residual_preop.tex (thesis section "Low-rank residual model with FMCIB",
sweep_configs/preop/s4_preop_semoffset_gse.yaml, run_1797076356). No results on this slide.

    uv run python -m scripts.figures.models_lowrank_fmcib_diagram_slide

Writes outputs/models_lowrank_fmcib_diagram_slide.png and .svg.
"""

import argparse

import matplotlib.pyplot as plt

from matplotlib.patches import Ellipse, FancyBboxPatch

from scripts.figures.diagram import ASPECT, arrow, box, legend
from scripts.figures.style import COLOR, MARGIN_X, SIZE, new_slide, save, slide_title

TS, DS = SIZE["body"], SIZE["caption"] - 0.5  # box title / detail sizes


def b(fig, x0, x1, y0, y1, title, detail=None, kind="data"):
    box(fig, x0, y0, x1 - x0, y1 - y0, title, detail, kind=kind, title_size=TS, detail_size=DS, pad=0.008)


def op(fig, x, y, sym, r=0.016):
    """Round operator node: "dot" (⊙, element-wise product), "times" or "plus". Returns (rx, ry).

    The symbol is drawn as lines, not as a glyph, so it sits exactly in the centre of the circle
    (font glyphs are placed by their bounding box and end up off-centre)."""
    ry = r * ASPECT
    kw = dict(transform=fig.transFigure, color=COLOR["text"], lw=1.4, solid_capstyle="round")
    fig.add_artist(Ellipse((x, y), 2 * r, 2 * ry, transform=fig.transFigure, fc="white", ec=COLOR["text2"], lw=1.2))
    if sym == "dot":
        d = 0.18 * r
        fig.add_artist(Ellipse((x, y), 2 * d, 2 * d * ASPECT, transform=fig.transFigure, fc=COLOR["text"], ec="none"))
    else:
        a = 0.45 * r if sym == "plus" else 0.33 * r  # half arm length in x
        if sym == "plus":
            segs = [((x - a, x + a), (y, y)), ((x, x), (y - a * ASPECT, y + a * ASPECT))]
        else:
            segs = [((x - a, x + a), (y - a * ASPECT, y + a * ASPECT)), ((x - a, x + a), (y + a * ASPECT, y - a * ASPECT))]
        for xs, ys in segs:
            fig.add_artist(plt.Line2D(xs, ys, **kw))
    return r, ry


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default="outputs/models_lowrank_fmcib_diagram_slide")
    ap.add_argument("--no-title", action="store_true", help="leave out the title and subtitle")
    args = ap.parse_args()

    fig = new_slide()
    slide_title(fig, "Models: FMCIB Low Rank",
                "The baseline's prediction, plus a small network on computed CT features that corrects it on the same 20 axes",
                show=not args.no_title, underline=COLOR["m_lowrank"])

    # columns (x0, x1)
    A = (MARGIN_X, 0.145)
    B = (0.17, 0.275)
    C = (0.30, 0.395)
    D = (0.43, 0.535)
    E = (0.56, 0.665)
    F = (0.69, 0.775)
    G = (0.80, 0.895)
    ox = 0.935  # operator column

    # ---------- network group (background) ----------
    gx0, gx1, gy0, gy1 = 0.418, 0.903, 0.48, 0.8
    fig.add_artist(FancyBboxPatch((gx0, gy0), gx1 - gx0, gy1 - gy0, boxstyle="round,pad=0,rounding_size=0.01",
                                  fc="#fafafa", ec="#bdbdbd", lw=1, ls=(0, (4, 3)), transform=fig.transFigure,
                                  mutation_aspect=ASPECT))
    fig.text(gx1 - 0.008, gy1 - 0.014, r"network $f_\theta$ · 44k trained parameters", fontsize=SIZE["caption"],
             color=COLOR["text2"], ha="right", va="top", style="italic")

    # ---------- imaging inputs ----------
    r2, r3 = (0.64, 0.74), (0.492, 0.59)
    b(fig, *A, *r2, "PyRadiomics", "6 groups", "ct")
    b(fig, *A, *r3, "CT crop", "50³ at 1 mm", "ct")
    b(fig, *B, *r3, "FMCIB", "4,096 features", "frozen_ct")
    b(fig, *C, *r3, "PCA", "16 components,\nfit per fold", "trained")
    c3 = sum(r3) / 2
    arrow(fig, (A[1], c3), (B[0], c3))
    arrow(fig, (B[1], c3), (C[0], c3))
    for r in (r2, r3):
        cy = sum(r) / 2
        arrow(fig, (C[1] if r is r3 else A[1], cy), (D[0], cy))

    # ---------- network ----------
    b(fig, *D, r3[0], r2[1], "Projection", "per group:\nLinear → LayerNorm\n\n7 tokens\nd = 64", "trained")
    ny = (0.566, 0.666)
    ncy = sum(ny) / 2
    b(fig, *E, *ny, "Encoder layer", "1 transformer layer\n4 heads, FF 128", "trained")
    b(fig, *F, *ny, "Mean pool", "over the tokens\n→ LayerNorm", "trained")
    b(fig, *G, *ny, "Linear 64 → 20", "zero at start\n" r"→ 20 scores $f_\theta$", "trained")
    arrow(fig, (D[1], ncy), (E[0], ncy))
    arrow(fig, (E[1], ncy), (F[0], ncy))
    arrow(fig, (F[1], ncy), (G[0], ncy))

    # ---------- σ ⊙ f, × Wᵀ, + offset ----------
    rx, ry = op(fig, ox, ncy, "dot")
    b(fig, 0.905, 0.97, 0.695, 0.8, r"$\sigma$", "SD of the\nresidual")
    arrow(fig, (ox, 0.695), (ox, ncy + ry))
    arrow(fig, (G[1], ncy), (ox - rx, ncy))

    my = 0.42
    op(fig, ox, my, "times")
    wy = (my - 0.045, my + 0.045)
    b(fig, F[0], G[1], *wy, r"Gene axes $W^{\top}$", "same 20 axes as the baseline", "fixed")
    arrow(fig, (ox, ncy - ry), (ox, my + ry))
    arrow(fig, (G[1], my), (ox - rx, my))

    py = 0.29
    op(fig, ox, py, "plus")
    arrow(fig, (ox, my - ry), (ox, py + ry))

    # ---------- baseline (offset) branch ----------
    cy0, cy1 = py - 0.05, py + 0.05
    b(fig, *A, py + 0.005, cy1, "Demographics · 5", None, "clinical")
    b(fig, *A, cy0, py - 0.005, "Semantic CT · 52", None, "ct")
    b(fig, B[0], C[1], cy0, cy1, "Low-rank baseline", "ridge onto the 20 gene axes;\ncross-fitted for training patients",
      "fixed")
    # plain-text title so it sits on the same line as the other box titles (mathtext would make its box
    # taller and use another font); "base" is added as a subscript in the deck font
    b(fig, *D, cy0, cy1, "Offset ŷ", "all genes")
    t = fig.texts[-2]  # the title just drawn (the detail is the last text)
    bb = t.get_window_extent(fig.canvas.get_renderer()).transformed(fig.transFigure.inverted())
    fig.text(bb.x1 - 0.0005, bb.y0 - 0.001, "base", fontsize=SIZE["caption"], weight="bold", va="baseline")
    for yy in (py + 0.0275, py - 0.0275):
        arrow(fig, (A[1], yy), (B[0], yy))
    arrow(fig, (C[1], py), (D[0], py))
    arrow(fig, (D[1], py), (ox - rx, py))

    # ---------- output ----------
    b(fig, 0.845, 0.97, 0.1, 0.19, "Expression ŷ", "all genes of the fold")
    arrow(fig, (ox, py - ry), (ox, 0.19))

    # the model in one line
    fig.text(MARGIN_X, 0.415, r"ŷ = ŷ$_{\rm base}$ + $W^{\top}(\sigma \odot f_\theta(x_{\rm img}))$", fontsize=15,
             va="center")

    # ---------- legend + how it works ----------
    legend(fig, MARGIN_X, 0.205, ["data", "trained", "frozen_ct", "fixed"], gap=0.2,
           labels={"trained": "trained on GSE103584", "frozen_ct": "pretrained (FMCIB), frozen",
                   "fixed": "fitted beforehand on the training patients, fixed"})
    items = [
        ("Starts at the baseline.",
         "The last layer is zero at start, so training begins exactly at the baseline's prediction."),
        ("Computed CT only.",
         "The network sees 6 PyRadiomics groups + 1 FMCIB token; demographics and semantic CT enter only via the offset."),
        ("Small and low-rank.",
         "It only predicts 20 axis scores, scaled by σ (spread of the residual on each axis); loss on the total ŷ."),
    ]
    y = 0.15
    for head, body in items:
        fig.text(MARGIN_X, y, "•", fontsize=SIZE["body"], va="top")
        fig.text(MARGIN_X + 0.012, y, head, fontsize=SIZE["body"], weight="bold", va="top")
        fig.text(MARGIN_X + 0.165, y, body, fontsize=SIZE["body"], va="top")
        y -= 0.042

    save(fig, args.out)


if __name__ == "__main__":
    main()
