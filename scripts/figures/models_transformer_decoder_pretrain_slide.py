"""
Slide figure: Models: Transformer, pretraining 1. The gene decoder is pretrained on TCGA as a
masked-expression autoencoder (thesis section "Pretraining the gene decoder on TCGA",
paper/figures/pretraining.tex panel b; code scripts/pretrain_gene_decoder.py).

Numbers are the thesis numbers (final pretraining run).

    uv run python -m scripts.figures.models_transformer_decoder_pretrain_slide

Writes outputs/models_transformer_decoder_pretrain_slide.png and .svg.
"""

import argparse

from scripts.figures.diagram import arrow, box, facts, legend, stat
from scripts.figures.style import COLOR, MARGIN_X, SIZE, new_slide, save, section_heading, slide_title


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default="outputs/models_transformer_decoder_pretrain_slide")
    ap.add_argument("--no-title", action="store_true", help="leave out the title and subtitle")
    args = ap.parse_args()

    fig = new_slide()
    top = slide_title(fig, "Models: Transformer",
                      "Pretraining 1: the gene decoder learns expression structure from TCGA (no CT)",
                      show=not args.no_title, underline=COLOR["m_transformer"])
    L0, L1, R0, R1 = MARGIN_X, 0.47, 0.53, 1 - MARGIN_X
    green = COLOR["rna"]

    # ---------- flow ----------
    section_heading(fig, L0, L1, top - 0.005, "Masked-expression autoencoder", green)
    steps = [
        ("TCGA expression x", "4,000-gene vocabulary · 1,017 LUAD + LUSC tumors", "data"),
        ("Hide 50% of the genes", r"input: masked values and the mask, $[x \odot m,\ m]$", "data"),
        ("RNA encoder", "Linear → GELU → Linear → K = 8 latent tokens", "pretrain"),
        ("Gene decoder layer + output head", "1,000 randomly drawn gene queries per step", "pretrain"),
        ("Loss: MSE on the hidden genes only", None, "loss"),
    ]
    h, gap, y = 0.082, 0.03, top - 0.05
    for i, (t, d, k) in enumerate(steps):
        hh = h if d else 0.055
        box(fig, L0, y - hh, L1 - L0, hh, t, d, kind=k)
        if i < len(steps) - 1:
            arrow(fig, (L0 + 0.03, y - hh), (L0 + 0.03, y - hh - gap), dashed=(i == len(steps) - 2))
        y -= hh + gap
    legend(fig, L0, y - 0.01, ["data", "pretrain", "loss"], gap=0.12,
           labels={"pretrain": "trained here"})

    # ---------- training facts ----------
    section_heading(fig, R0, R1, top - 0.005, "Training", green)
    facts(fig, R0, top - 0.055, [
        ("Vocabulary", "the 4,000 most variable TCGA genes\nthat also appear in GSE103584"),
        ("Schedule", r"300 epochs, batch 32, AdamW, learning rate $3\times10^{-4}$"),
        ("Held out", "10% of the tumors, for logging only"),
    ], value_dx=0.1)

    # ---------- result of the pretraining task ----------
    sy = top - 0.28
    section_heading(fig, R0, R1, sy, "How well it fills in hidden genes", green)
    stat(fig, R0, sy - 0.04, "R² 0.60", "915 training tumors", "mean per-gene r 0.78")
    stat(fig, R0 + 0.22, sy - 0.04, "R² 0.55", "102 held-out tumors", "mean per-gene r 0.75")

    # ---------- what is kept ----------
    ky = sy - 0.215
    fig.text(R0, ky, "KEPT FOR THE TRANSFORMER", fontsize=SIZE["group"], weight="bold", color=COLOR["text2"],
             va="top")
    kept = [
        ("RNA encoder", "frozen; gives the alignment targets"),
        ("Gene decoder + output head", "frozen"),
        ("Gene queries", "start from TCGA, stay trainable"),
    ]
    yy = ky - 0.04
    for head, body in kept:
        fig.text(R0, yy, "•", fontsize=SIZE["body"], va="top")
        fig.text(R0 + 0.013, yy, head, fontsize=SIZE["body"], weight="bold", va="top")
        fig.text(R0 + 0.185, yy, body, fontsize=SIZE["body"], color=COLOR["text2"], va="top")
        yy -= 0.042

    save(fig, args.out)


if __name__ == "__main__":
    main()
