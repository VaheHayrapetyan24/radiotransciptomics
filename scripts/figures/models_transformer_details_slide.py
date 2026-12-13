"""
Slide figure: Models: Transformer, components and settings, plus a small diagram of the per-group
tokenizer MLP (thesis section "Transformer with pretrained image encoder and gene decoder",
paper/figures/tokenizer.tex). No model results on this slide.

    uv run python -m scripts.figures.models_transformer_details_slide

Writes outputs/models_transformer_details_slide.png and .svg.
"""

import argparse

from matplotlib.lines import Line2D
from matplotlib.patches import Ellipse, FancyBboxPatch

from scripts.figures.diagram import ASPECT, arrow, box
from scripts.figures.style import COLOR, MARGIN_X, MONO, SIZE, new_slide, save, section_heading, slide_title

COMPONENTS = [
    ("Tokenizer", "one small MLP per feature group (diagram below), + a learned position embedding"),
    ("Image token", "the frozen 3D ResNet from pretraining 2 turns the CT patch into one token"),
    ("Encoder", "self-attention across the 12 tokens: 1 layer, 2 heads, GELU, dropout 0.15"),
    ("Latent bridge", "Perceiver-style: 8 learned queries summarize the tokens into 8 latents ẑ"),
    ("Gene decoder", "DETR-style: one query per gene reads the latents; decoder and head frozen"),
    ("Alignment loss", "stage 1: pulls ẑ toward the latents z the RNA encoder makes from the expression"),
    ("Expression loss", "stage 2: 0.4 MSE + 0.1 PCS + 0.5 PCG, trains only the 2,000 gene queries"),
    ("Training", r"AdamW, lr $5\times10^{-5}$, batch 16: stage 1 300 epochs, stage 2 150 (no weight decay)"),
]

SETTINGS = [
    ("Token / model width", "256"),
    ("Attention heads", "2"),
    ("Encoder layers", "1"),
    ("Latent queries K", "8"),
    ("Decoder layers", "1, frozen"),
    ("Feed-forward width", "512"),
    ("Dropout", "0.15"),
    ("Gene queries / outputs", "2,000"),
    ("Parameters", "6.8M"),
    ("Trained: stage 1 / 2", "1.8M / 0.5M"),
]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default="outputs/models_transformer_details_slide")
    ap.add_argument("--no-title", action="store_true", help="leave out the title and subtitle")
    args = ap.parse_args()

    fig = new_slide()
    top = slide_title(fig, "Models: Transformer", "Components, settings and the tokenizer",
                      show=not args.no_title, underline=COLOR["m_transformer"])
    L0, L1, R0, R1 = MARGIN_X, 0.66, 0.71, 1 - MARGIN_X
    dark = COLOR["text"]

    # ---------- components ----------
    section_heading(fig, L0, L1, top - 0.005, "Components", dark)
    y = top - 0.055
    for i, (head, body) in enumerate(COMPONENTS, 1):
        # baseline alignment, so a line with a superscript doesn't sit lower than its label
        yb = y - 0.02
        fig.text(L0, yb, f"{i}.", fontsize=SIZE["body"], weight="bold", va="baseline")
        fig.text(L0 + 0.018, yb, head, fontsize=SIZE["body"], weight="bold", va="baseline")
        fig.text(L0 + 0.125, yb, body, fontsize=SIZE["body"], va="baseline")
        y -= 0.04

    # ---------- settings ----------
    section_heading(fig, R0, R1, top - 0.005, "Settings", dark)
    y = top - 0.055
    for label, value in SETTINGS:
        fig.text(R0, y, label, fontsize=SIZE["body"], color=COLOR["text2"], va="top")
        fig.text(R1, y, value, fontsize=SIZE["body"], family=MONO, ha="right", va="top")
        y -= 0.034

    # ---------- tokenizer ----------
    ty = 0.36
    section_heading(fig, L0, R1, ty, "Tokenizer: one MLP per feature group", dark)
    bh, by = 0.085, 0.165
    cy = by + bh / 2

    # input
    box(fig, L0, by - 0.015, 0.14, bh + 0.03, "Group features $x_g$", "e.g. Associated Findings\n$d_g$ = 13", kind="data",
        title_size=SIZE["body"], detail_size=SIZE["caption"] - 0.5, pad=0.008)

    # MLP bracket
    layers = [("Linear", "$d_g$ → 256"), ("GELU", None), ("Dropout", None), ("Linear", "256 → 256"),
              ("LayerNorm", None)]
    mx0, mx1 = 0.21, 0.66
    fig.add_artist(FancyBboxPatch((mx0 - 0.012, by - 0.03), mx1 - mx0 + 0.024, bh + 0.075,
                                  boxstyle="round,pad=0,rounding_size=0.01", fc="#fafafa", ec="#bdbdbd", lw=1,
                                  ls=(0, (3, 2)), transform=fig.transFigure, mutation_aspect=ASPECT))
    fig.text(mx0, by + bh + 0.03, "MLP projection (its own weights for each of the 11 groups)",
             fontsize=SIZE["caption"], color=COLOR["text2"], va="center")
    lg = 0.014
    lw = (mx1 - mx0 - (len(layers) - 1) * lg) / len(layers)
    for i, (t, d) in enumerate(layers):
        x = mx0 + i * (lw + lg)
        box(fig, x, by, lw, bh, t, d, kind="trained", center=True, title_size=SIZE["caption"] + 0.5,
            detail_size=SIZE["caption"] - 0.5)
        if i < len(layers) - 1:
            arrow(fig, (x + lw, cy), (x + lw + lg, cy))
    arrow(fig, (L0 + 0.14, cy), (mx0 - 0.012, cy))

    # + position embedding
    px, rx = 0.715, 0.017
    ry = rx * ASPECT
    fig.add_artist(Ellipse((px, cy), 2 * rx, 2 * ry, transform=fig.transFigure, fc="white", ec=COLOR["text2"], lw=1.2))
    # draw the plus as two lines so it sits exactly in the centre (a "+" glyph sits off-centre)
    arm = rx * 0.5
    fig.add_artist(Line2D([px - arm, px + arm], [cy, cy], transform=fig.transFigure, color=COLOR["text"], lw=1.3))
    fig.add_artist(Line2D([px, px], [cy - arm * ASPECT, cy + arm * ASPECT], transform=fig.transFigure,
                          color=COLOR["text"], lw=1.3))
    arrow(fig, (mx1 + 0.012, cy), (px - rx, cy))
    box(fig, px - 0.06, by - 0.105, 0.12, 0.06, "Position embedding", "learned, one per group", kind="trained",
        center=True, title_size=SIZE["caption"], detail_size=SIZE["caption"] - 1)
    arrow(fig, (px, by - 0.045), (px, cy - ry))

    # dropout -> token
    dx0, dw = 0.765, 0.075
    box(fig, dx0, by, dw, bh, "Dropout", None, kind="trained", center=True, title_size=SIZE["caption"] + 0.5)
    arrow(fig, (px + rx, cy), (dx0, cy))
    tx0 = 0.875
    box(fig, tx0, by, R1 - tx0, bh, "Token $t_g$", "256 numbers", kind="data", center=True,
        title_size=SIZE["body"], detail_size=SIZE["caption"])
    arrow(fig, (dx0 + dw, cy), (tx0, cy))

    save(fig, args.out)


if __name__ == "__main__":
    main()
