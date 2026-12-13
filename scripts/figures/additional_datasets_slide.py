"""
Slide figure: the public datasets used besides the main one (NSCLC Radiogenomics / GSE103584).

Left: the two CT collections used for self-supervised pretraining of the CNN image encoder
(LIDC-IDRI, NSCLC-Radiomics). Right: TCGA lung RNA-seq (LUAD + LUSC), used for pretraining the
gene decoder and, as an alternative, for the 20 expression axes (the final models use the training
patients' own axes, which predicted better).

Counts are read from disk where cheap and fall back to the thesis numbers otherwise:
- data/ssl_ct_idri_64/: one .npy per pretraining patch (LIDC-IDRI-*, LUNG1-*)
- data/tcga_lung/tcga_lung_fpkm.npz: the harmonised TCGA matrix (samples, genes, project)
Dataset sizes (1,018 LIDC-IDRI scans, 422 NSCLC-Radiomics patients) are from the dataset papers,
as cited in the thesis. DeepLesion (FMCIB's own pretraining data) is not shown.

    uv run python -m scripts.figures.additional_datasets_slide

Writes outputs/additional_datasets_slide.png and .svg. Style: scripts/figures/style.py.
"""

import argparse
from pathlib import Path

import numpy as np
from matplotlib.patches import FancyBboxPatch

from scripts.figures.style import COLOR, MARGIN_X, SIZE, new_slide, save, section_heading, slide_title

PATCH_DIR = Path("data/ssl_ct_idri_64")
TCGA_NPZ = Path("data/tcga_lung/tcga_lung_fpkm.npz")


def counts():
    c = {"lidc": 875, "lung1": 421, "luad": 516, "lusc": 501, "tcga_genes": 18623}
    if PATCH_DIR.is_dir():
        names = [p.name for p in PATCH_DIR.glob("*.npy")]
        c["lidc"] = sum(n.startswith("LIDC-IDRI") for n in names)
        c["lung1"] = sum(n.startswith("LUNG1") for n in names)
    if TCGA_NPZ.is_file():
        z = np.load(TCGA_NPZ, allow_pickle=True)
        proj = z["project"]
        c["luad"], c["lusc"] = int((proj == "LUAD").sum()), int((proj == "LUSC").sum())
        c["tcga_genes"] = int(z["genes"].shape[0])
    c["tcga"] = c["luad"] + c["lusc"]
    return c


def card(fig, x0, x1, y_top, y_bot, name, source, big, big_label, facts, color, value_x=0.085):
    """Bordered card: name + source top-left, the used count top-right, then label/value rows."""
    fig.add_artist(
        FancyBboxPatch((x0, y_bot), x1 - x0, y_top - y_bot, boxstyle="round,pad=0,rounding_size=0.01",
                       fc="white", ec=color, lw=1.2, transform=fig.transFigure, mutation_aspect=11.02 / 6.2)
    )
    pad = 0.015
    fig.text(x0 + pad, y_top - 0.02, name, fontsize=12, weight="bold", va="top")
    fig.text(x0 + pad, y_top - 0.068, source, fontsize=SIZE["caption"], color=COLOR["text2"], va="top")
    fig.text(x1 - pad, y_top - 0.015, big, fontsize=20, weight="bold", va="top", ha="right")
    fig.text(x1 - pad, y_top - 0.075, big_label, fontsize=SIZE["caption"], color=COLOR["text2"], va="top", ha="right")
    y = y_top - 0.125
    for label, value in facts:
        fig.text(x0 + pad, y, label, fontsize=SIZE["body"], color=COLOR["text2"], va="top")
        fig.text(x0 + pad + value_x, y, value, fontsize=SIZE["body"], va="top", linespacing=1.3)
        y -= 0.03 * (value.count("\n") + 1) + 0.024


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default="outputs/additional_datasets_slide")
    ap.add_argument("--no-title", action="store_true", help="leave out the title and subtitle")
    args = ap.parse_args()
    c = counts()

    fig = new_slide()
    top = slide_title(
        fig,
        "Additional datasets",
        "Public datasets used besides NSCLC Radiogenomics. None has both CT and RNA-seq, so each feeds one side of the model.",
        show=not args.no_title,
    )
    L0, L1, R0, R1 = MARGIN_X, 0.475, 0.52, 1 - MARGIN_X

    # ---------- CT ----------
    section_heading(fig, L0, L1, top - 0.005, "CT (no RNA-seq)", COLOR["ct"])
    card(fig, L0, L1, top - 0.045, top - 0.285, "LIDC-IDRI", "TCIA · Armato et al. 2011",
         f"{c['lidc']:,}", "scans used",
         [("Dataset", "1,018 chest CT scans, nodules marked by 4 radiologists"),
          ("Lesions", "benign, primary lung cancer and metastases")],
         COLOR["ct"])
    card(fig, L0, L1, top - 0.31, top - 0.55, "NSCLC-Radiomics (Lung1)", "TCIA · Aerts et al. 2014",
         f"{c['lung1']:,}", "scans used",
         [("Dataset", "CT + tumor segmentation of 422 NSCLC patients"),
          ("Excluded", "1 patient: segmentation does not match the scan")],
         COLOR["ct"])
    y = top - 0.585
    fig.text(L0, y, "USED FOR", fontsize=SIZE["group"], weight="bold", color=COLOR["text2"], va="top")
    fig.text(L0, y - 0.04, "•", fontsize=SIZE["body"], va="top")
    fig.text(L0 + 0.015, y - 0.04, "Image encoder pretraining", fontsize=SIZE["body"], weight="bold", va="top")

    # ---------- RNA ----------
    section_heading(fig, R0, R1, top - 0.005, "RNA-seq (no CT)", COLOR["rna"])
    card(fig, R0, R1, top - 0.045, top - 0.55, "TCGA lung: LUAD + LUSC", "NCI GDC via UCSC Xena",
         f"{c['tcga']:,}", "tumors used",
         [("Samples", f"one primary tumor per patient\n{c['luad']} adenocarcinoma + {c['lusc']} squamous cell"),
          ("Genes", f"{c['tcga_genes']:,} after mapping IDs to gene symbols"),
          ("Matched to\nGSE103584", "back to linear FPKM, values below GSE's detection\n"
                                    "limit → 0, log10(x+1), z-scored within TCGA"),
          ("Why", "≈ 9× the main cohort: enough tumors to learn\nhow genes vary together, for pretraining")],
         COLOR["rna"], value_x=0.105)
    y = top - 0.585
    fig.text(R0, y, "USED FOR", fontsize=SIZE["group"], weight="bold", color=COLOR["text2"], va="top")
    uses = [
        ("Gene decoder pretraining", "masked-expression autoencoder for the Transformer"),
        ("Alternative gene axes", "PCA of TCGA, tested against the training patients' own axes:\n"
                                  "worse (mean r 0.160 vs 0.170), so not used in the final models"),
    ]
    yy = y - 0.04
    for head, body in uses:
        fig.text(R0, yy, "•", fontsize=SIZE["body"], va="top")
        fig.text(R0 + 0.015, yy, head, fontsize=SIZE["body"], weight="bold", va="top")
        fig.text(R0 + 0.015, yy - 0.035, body, fontsize=SIZE["body"], va="top", linespacing=1.3)
        yy -= 0.085

    save(fig, args.out)


if __name__ == "__main__":
    main()
