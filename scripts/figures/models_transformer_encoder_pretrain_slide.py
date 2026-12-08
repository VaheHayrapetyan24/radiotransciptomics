"""
Slide figure: Models: Transformer, pretraining 2. The 3D image encoder is pretrained by predicting
which of 10 rotations was applied to a CT + mask patch (thesis section "Pretraining the image
encoder", paper/figures/pretraining.tex panel a, paper/figures/resnet.tex).

The example is a real pretraining patch (data/ssl_ct_idri_64/<name>.npy, 2 x 64^3, channel 0 CT,
channel 1 mask), middle axial slice, unrotated and after three of the ten rotations.
Accuracy numbers are the thesis numbers (final pretraining run).

    uv run python -m scripts.figures.models_transformer_encoder_pretrain_slide

Writes outputs/models_transformer_encoder_pretrain_slide.png and .svg.
"""

import argparse

import numpy as np
from matplotlib.patches import Ellipse, FancyBboxPatch

from scripts.figures.diagram import ASPECT, KINDS, arrow, box, legend, stat
from scripts.figures.style import COLOR, MARGIN_X, SIZE, new_slide, save, section_heading, slide_title

PATCH_DIR = "data/ssl_ct_idri_64"

# (label, axes of the (z, y, x) volume to rotate in, number of 90° turns)
ROTATIONS = [
    ("original", None, 0),
    ("90° axial", (1, 2), 1),
    ("180° coronal", (0, 1), 2),
    ("90° sagittal", (0, 2), 1),
]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default="outputs/models_transformer_encoder_pretrain_slide")
    ap.add_argument("--patch", default="LIDC-IDRI-0146", help="example patch name in data/ssl_ct_idri_64")
    ap.add_argument("--no-title", action="store_true", help="leave out the title and subtitle")
    args = ap.parse_args()

    patch = np.load(f"{PATCH_DIR}/{args.patch}.npy")  # (2, 64, 64, 64)

    fig = new_slide()
    top = slide_title(fig, "Models: Transformer",
                      "Pretraining 2: the image encoder learns CT shape from 1,296 unlabeled tumors (no RNA)",
                      show=not args.no_title, underline=COLOR["m_transformer"])
    L0, L1, R0, R1 = MARGIN_X, 0.42, 0.48, 1 - MARGIN_X
    blue = COLOR["ct"]

    # ---------- flow ----------
    section_heading(fig, L0, L1, top - 0.005, "3D rotation prediction", blue)
    steps = [
        ("CT + tumor mask patch", "2 × 64³ voxels · 875 LIDC-IDRI + 421 NSCLC-Radiomics", "data"),
        ("Rotate by one of 10 orientations", "unchanged, or 90° / 180° / 270° in one of 3 planes", "data"),
        ("3D ResNet image encoder", "kept for the transformer", "pretrain"),
        ("Classification head", "10 outputs; discarded after pretraining", "pretrain"),
        ("Loss: cross-entropy on the rotation", None, "loss"),
    ]
    h, gap, y = 0.078, 0.02, top - 0.05
    for i, (t, d, k) in enumerate(steps):
        hh = h if d else 0.05
        box(fig, L0, y - hh, L1 - L0, hh, t, d, kind=k)
        if i < len(steps) - 1:
            arrow(fig, (L0 + 0.03, y - hh), (L0 + 0.03, y - hh - gap), dashed=(i == len(steps) - 2))
        y -= hh + gap
    legend(fig, L0, y - 0.01, ["data", "pretrain", "loss"], gap=0.12, labels={"pretrain": "trained here"})

    # ---------- result of the pretraining task ----------
    sy = y - 0.065
    fig.text(L0, sy, "ROTATION IDENTIFIED", fontsize=SIZE["group"], weight="bold", color=COLOR["text2"], va="top")
    sy -= 0.035
    stat(fig, L0, sy, "81%", "training", "1,166 patches", size=18)
    stat(fig, L0 + 0.13, sy, "62%", "validation", "130 patches, best epoch 52", size=18)
    stat(fig, L0 + 0.28, sy, "10%", "random guess", "1 of 10 rotations", size=18)

    # ---------- example patch ----------
    section_heading(fig, R0, R1, top - 0.005, "Example: one patch, four of the ten rotations", blue)
    n = len(ROTATIONS)
    pw = 0.085
    pg = (R1 - R0 - n * pw) / (n - 1)
    ph = pw * ASPECT
    py = top - 0.05 - ph
    for i, (label, axes, k) in enumerate(ROTATIONS):
        vol = patch if axes is None else np.rot90(patch, k, axes=(axes[0] + 1, axes[1] + 1))
        ax = fig.add_axes([R0 + i * (pw + pg), py, pw, ph])
        ax.imshow(vol[0, 32], cmap="gray", vmin=0, vmax=1, interpolation="nearest")
        ax.contour(vol[1, 32], [0.5], colors=COLOR["mask"], linewidths=1.0)
        ax.set_xticks([]); ax.set_yticks([])
        for s in ax.spines.values():
            s.set_visible(False)
        fig.text(R0 + i * (pw + pg) + pw / 2, py - 0.01, label, fontsize=SIZE["caption"], ha="center", va="top")
    fig.text(R0, py - 0.045, "Tumor mask is shown with lime. The encoder sees the whole 3D patch and the mask.",
             fontsize=SIZE["caption"], color=COLOR["text2"], va="top")

    # ---------- encoder, as in thesis Figure 4 (paper/figures/resnet.tex) ----------
    ey = py - 0.1
    fig.text(R0, ey, "3D ResNet style Image Encoder", fontsize=SIZE["panel"], weight="bold", va="top")
    bh, bgap = 0.03, 0.016
    y0 = ey - 0.055  # top of the first box
    fs = SIZE["tick"] + 0.5

    def node(x, yt, w, text, kind, h=bh):
        edge, fill, lw, ls = KINDS[kind]
        fig.add_artist(FancyBboxPatch((x, yt - h), w, h, boxstyle="round,pad=0,rounding_size=0.005", fc=fill,
                                      ec=edge, lw=lw * 0.8, ls=ls, transform=fig.transFigure, mutation_aspect=ASPECT))
        fig.text(x + w / 2, yt - h / 2, text, fontsize=fs, ha="center", va="center", linespacing=1.2)

    def down(x, yt, label=None, h=bh, label_x=None):
        arrow(fig, (x, yt - h), (x, yt - h - bgap))
        if label:
            fig.text(label_x, yt - h - bgap / 2, label, fontsize=fs - 0.5, color=COLOR["text2"], va="center")

    # (a) encoder
    ax0, aw = R0, 0.2
    fig.text(ax0 + aw / 2, y0 + 0.012, "(a) Image encoder", fontsize=SIZE["caption"], color=COLOR["text2"],
             ha="center", va="bottom")
    enc = [
        ("CT + mask patch", "data", "2×64³"),
        ("Stem: Conv3D 3³, 16 → BatchNorm\n→ ReLU → MaxPool 2³", "pretrain", "16×32³"),
        ("ResBlock3D, 32, stride 2", "pretrain", "32×16³"),
        ("ResBlock3D, 64, stride 2", "pretrain", "64×8³"),
        ("ResBlock3D, 128, stride 2", "pretrain", "128×4³"),
        ("ResBlock3D, 256, stride 2", "pretrain", "256×2³"),
        ("Global average pool", "pretrain", "256"),
        ("Dropout → Linear", "pretrain", "256"),
        ("Image token", "data", None),
    ]
    yt = y0
    for i, (t, k, shape) in enumerate(enc):
        hh = bh * 1.8 if "\n" in t else bh
        node(ax0, yt, aw, t, k, hh)
        if i < len(enc) - 1:
            down(ax0 + aw / 2, yt, shape, hh, label_x=ax0 + aw + 0.008)
        yt -= hh + bgap

    # (b) ResBlock3D
    bx0, bw = 0.745, 0.125
    fig.text(bx0 + bw / 2, y0 + 0.012, "(b) ResBlock3D", fontsize=SIZE["caption"], color=COLOR["text2"],
             ha="center", va="bottom")
    res = [
        ("Input, $c_{in}$ channels", "data"),
        ("Conv3D 3³, $c_{out}$, stride $s$", "pretrain"),
        ("BatchNorm → ReLU", "pretrain"),
        ("Conv3D 3³, $c_{out}$, stride 1", "pretrain"),
        ("BatchNorm", "pretrain"),
        ("+", None),
        ("ReLU", "pretrain"),
        ("Output, $c_{out}$ channels", "data"),
    ]
    yt = y0
    cx = bx0 + bw / 2
    ys = {}
    for i, (t, k) in enumerate(res):
        ys[i] = yt
        if k is None:  # the addition node
            r = bh / 2 / ASPECT
            fig.add_artist(Ellipse((cx, yt - bh / 2), 2 * r, bh, transform=fig.transFigure, fc="white",
                                   ec=COLOR["text2"], lw=1))
            fig.text(cx, yt - bh / 2, "+", fontsize=SIZE["body"], ha="center", va="center")
        else:
            node(bx0, yt, bw, t, k)
        if i < len(res) - 1:
            down(cx, yt)
        yt -= bh + bgap
    # skip connection: input -> 1³ conv -> BN -> into the +
    sx0, sw = bx0 + bw + 0.012, R1 - (bx0 + bw + 0.012)
    sy_top = ys[3] + bh / 2
    edge, fill, lw, ls = KINDS["pretrain"]
    fig.add_artist(FancyBboxPatch((sx0, sy_top - 2 * bh), sw, 2 * bh, boxstyle="round,pad=0,rounding_size=0.005",
                                  fc=fill, ec=edge, lw=lw * 0.8, transform=fig.transFigure, mutation_aspect=ASPECT))
    fig.text(sx0 + sw / 2, sy_top - bh, "Conv3D 1³,\nstride $s$\n→ BatchNorm", fontsize=fs - 0.5, ha="center",
             va="center", linespacing=1.2)
    scx = sx0 + sw / 2
    arrow(fig, (bx0 + bw, ys[0] - bh / 2), (scx, sy_top), connection="angle,angleA=0,angleB=90,rad=0")
    arrow(fig, (scx, sy_top - 2 * bh), (cx + bh / 2 / ASPECT, ys[5] - bh / 2),
          connection="angle,angleA=-90,angleB=0,rad=0")
    fig.text(scx + 0.004, (ys[0] - bh / 2 + sy_top) / 2 + 0.01, "skip", fontsize=fs - 0.5, color=COLOR["text2"],
             style="italic", va="center")

    save(fig, args.out)


if __name__ == "__main__":
    main()
