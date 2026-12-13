"""
Slide figure: Models: Transformer, the full model diagram. Redrawn from paper/figures/transformer_preop.tex
(thesis section "Transformer with pretrained image encoder and gene decoder"), laid out left to right
to fit 16:9 (pre-operative inputs: demographics, semantic CT, PyRadiomics, CT patch;
sweep_configs/preop/transformer_v3_preop_two_stage.yaml). No results on this slide.

    uv run python -m scripts.figures.models_transformer_diagram_slide

Writes outputs/models_transformer_diagram_slide.png and .svg.
"""

import argparse

from scripts.figures.diagram import arrow, box, legend
from scripts.figures.style import COLOR, MARGIN_X, SIZE, new_slide, save, slide_title

TS, DS = SIZE["body"], SIZE["caption"] - 0.5  # box title / detail sizes


def b(fig, xy, title, detail=None, kind="data"):
    x0, x1, y0, y1 = xy
    box(fig, x0, y0, x1 - x0, y1 - y0, title, detail, kind=kind, title_size=TS, detail_size=DS, pad=0.008)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default="outputs/models_transformer_diagram_slide")
    ap.add_argument("--no-title", action="store_true", help="leave out the title and subtitle")
    args = ap.parse_args()

    fig = new_slide()
    slide_title(fig, "Models: Transformer",
                "Full model: tabular and CT tokens → transformer encoder → pretrained gene decoder",
                show=not args.no_title, underline=COLOR["m_transformer"])

    # columns (x0, x1)
    cA = (MARGIN_X, 0.165)
    cB = (0.2, 0.335)
    cC = (0.37, 0.455)
    cD = (0.485, 0.625)
    cE = (0.66, 0.79)
    cF = (0.82, 1 - MARGIN_X)

    # ---------- inputs ----------
    ih = 0.085
    rows = {"clin": 0.685, "sem": 0.575, "rad": 0.465, "ct": 0.3}  # lower edges
    b(fig, (*cA, rows["clin"], rows["clin"] + ih), "Demographics", "1 feature group", "clinical")
    b(fig, (*cA, rows["sem"], rows["sem"] + ih), "Semantic CT", "4 feature groups")
    b(fig, (*cA, rows["rad"], rows["rad"] + ih), "PyRadiomics", "6 feature groups")
    b(fig, (*cA, rows["ct"], rows["ct"] + ih), "CT + mask", "2 × 64³ patch", "ct")

    # ---------- tokenizer + image encoder ----------
    tok = (*cB, rows["rad"], rows["clin"] + ih)
    b(fig, tok, "Tokenizer", "one small MLP\nper feature group\n+ learned position\nembedding", "trained")
    cnn = (*cB, rows["ct"], rows["ct"] + ih)
    b(fig, cnn, "3D ResNet", "rotation-pretrained", "frozen_ct")
    for k in ("clin", "sem", "rad"):
        yy = rows[k] + ih / 2
        arrow(fig, (cA[1], yy), (cB[0], yy))
    arrow(fig, (cA[1], rows["ct"] + ih / 2), (cB[0], rows["ct"] + ih / 2))

    # ---------- tokens ----------
    tokens = (*cC, rows["ct"], rows["clin"] + ih)
    b(fig, tokens, "12 tokens", "11 groups\n+ 1 image\n\n256 numbers\neach")
    arrow(fig, (cB[1], (tok[2] + tok[3]) / 2), (cC[0], (tok[2] + tok[3]) / 2))
    arrow(fig, (cB[1], rows["ct"] + ih / 2), (cC[0], rows["ct"] + ih / 2))

    # ---------- main row: encoder -> bridge -> latents ----------
    mh = 0.13
    my0 = 0.475
    cy = my0 + mh / 2
    b(fig, (*cD, my0, my0 + mh), "Transformer encoder", "1 layer, 2 heads\nd = 256, feed-forward 512", "trained")
    b(fig, (*cE, my0, my0 + mh), "Latent bridge", "K = 8 learned queries\nattend to the 12 tokens", "trained")
    b(fig, (*cF, my0, my0 + mh), "Latents ẑ", "8 × 256")
    arrow(fig, (cC[1], cy), (cD[0], cy))
    arrow(fig, (cD[1], cy), (cE[0], cy))
    arrow(fig, (cE[1], cy), (cF[0], cy))

    # ---------- alignment branch (top) ----------
    ah, ay0 = 0.1, 0.675
    b(fig, (*cD, ay0, ay0 + ah), "Measured expression", "training patients only")
    b(fig, (*cE, ay0, ay0 + ah), "RNA encoder", "TCGA-pretrained,\ngives the target z", "frozen_rna")
    b(fig, (*cF, ay0, ay0 + ah), "Alignment loss", r"$\Vert ẑ - z \Vert^2$" "\nstage 1", "loss")
    acy = ay0 + ah / 2
    arrow(fig, (cD[1], acy), (cE[0], acy))
    arrow(fig, (cE[1], acy), (cF[0], acy), dashed=True)
    fx = (cF[0] + cF[1]) / 2
    arrow(fig, (fx, my0 + mh), (fx, ay0), dashed=True)

    # ---------- decoder (right, going down) ----------
    dh, dy0 = 0.1, 0.3
    b(fig, (*cF, dy0, dy0 + dh), "Gene decoder layer", "each gene query attends\nto the latents", "frozen_rna")
    b(fig, (*cE, dy0, dy0 + dh), "Gene queries", "G = 2,000, copied from\nTCGA by gene symbol", "trained")
    arrow(fig, (fx, my0), (fx, dy0 + dh), label="keys, values")
    arrow(fig, (cE[1], dy0 + dh / 2), (cF[0], dy0 + dh / 2))

    oh, oy0 = 0.1, 0.14
    b(fig, (*cF, oy0, oy0 + oh), "Output head", "one value per gene", "frozen_rna")
    b(fig, (*cE, oy0, oy0 + oh), "Expression ŷ", "2,000 genes")
    b(fig, (*cD, oy0, oy0 + oh), "Expression loss", "MSE + PCS + PCG\nstage 2", "loss")
    ocy = oy0 + oh / 2
    arrow(fig, (fx, dy0), (fx, oy0 + oh))
    arrow(fig, (cF[0], ocy), (cE[1], ocy))
    arrow(fig, (cE[0], ocy), (cD[1], ocy), dashed=True)

    # ---------- legend ----------
    fig.text(MARGIN_X, 0.23, "Two paths into the tokens: 11 tabular feature\ngroups and the CT patch. 6.8M parameters.\n"
             "Stage 1 (alignment loss): tokenizer, encoder, bridge.\n"
             "Stage 2 (expression loss): gene queries only.",
             fontsize=SIZE["caption"], color=COLOR["text2"], va="top", linespacing=1.35)
    legend(fig, MARGIN_X, 0.07, ["data", "trained", "frozen_ct", "frozen_rna", "loss"], gap=0.19)

    save(fig, args.out)


if __name__ == "__main__":
    main()
