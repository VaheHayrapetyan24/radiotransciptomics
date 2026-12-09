"""
Slide figure: Models: FMCIB Low Rank, slide 1. What the FMCIB foundation model is, and how we
cropped each tumor for it (thesis section "FMCIB features", scripts/preprocessing/precompute_fmcib.py).

The example is the real FMCIB input of the example patient (data/fmcib_crops/R01-003.npy,
50^3 at 1 mm, scaled (HU + 1024) / 3072), middle slice in the three planes, lung window.

    uv run python -m scripts.figures.models_lowrank_fmcib_slide

Writes outputs/models_lowrank_fmcib_slide.png and .svg.
"""

import argparse

import numpy as np
from matplotlib.patches import Rectangle

from scripts.figures.diagram import arrow, box, legend
from scripts.figures.style import COLOR, MARGIN_X, SIZE, SLIDE_H_IN, SLIDE_W_IN, new_slide, save, section_heading, \
    slide_title

CROP_DIR = "data/fmcib_crops"
WINDOW_W, WINDOW_L = 1500, -700  # lung window, as in the style guide


def bullets(fig, x, y, items, head_w, row=0.062, line=0.029):
    """Bold lead-in + body text rows, every line placed on its own baseline so the lead-in sits on the
    same baseline as the first body line. y is the first baseline. Returns the baseline after the last row."""
    for head, body in items:
        fig.text(x, y, head, fontsize=SIZE["body"], weight="bold", va="baseline")
        lines = body.split("\n")
        for i, text in enumerate(lines):
            fig.text(x + head_w, y - i * line, text, fontsize=SIZE["body"], va="baseline")
        y -= (len(lines) - 1) * line + row
    return y


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default="outputs/models_lowrank_fmcib_slide")
    ap.add_argument("--patient", default="R01-003")
    ap.add_argument("--no-title", action="store_true", help="leave out the title and subtitle")
    args = ap.parse_args()

    crop = np.load(f"{CROP_DIR}/{args.patient}.npy")  # (z, y, x) = 50^3, z ascending = towards superior
    hu = crop * 3072.0 - 1024.0
    lo, hi = WINDOW_L - WINDOW_W / 2, WINDOW_L + WINDOW_W / 2
    c = crop.shape[0] // 2
    views = [("axial", hu[c]), ("coronal", np.flipud(hu[:, c, :])), ("sagittal", np.flipud(hu[:, :, c]))]

    fig = new_slide()
    top = slide_title(fig, "Models: FMCIB Low Rank",
                      "A pretrained CT foundation model describes each tumor; we feed its features to a small model",
                      show=not args.no_title, underline=COLOR["m_lowrank"])
    L0, L1, R0, R1 = MARGIN_X, 0.47, 0.53, 1 - MARGIN_X
    blue = COLOR["ct"]

    # ---------- left: the foundation model ----------
    section_heading(fig, L0, L1, top - 0.005, "FMCIB: a CT foundation model", blue)
    y = bullets(fig, L0, top - 0.08, [
        ("Source", "Pai et al., Nature Machine Intelligence 2024"),
        ("Network", "3D ResNet-50, twice the usual channel width"),
        ("Pretraining", "self-supervised, contrastive; 11,467 CT lesions\nfrom DeepLesion, no labels"),
        ("Input", "50 × 50 × 50 mm crop at 1 mm, centered on the lesion"),
        ("Output", "one 4,096-number vector per lesion"),
        ("Why", "its features beat supervised models when training\ndata are small, and are more stable"),
    ], head_w=0.105)

    # small flow: what we do with it
    fy = y + 0.01
    fig.text(L0, fy, "HOW WE USE IT", fontsize=SIZE["group"], weight="bold", color=COLOR["text2"], va="top")
    bh, by = 0.1, fy - 0.03 - 0.1
    xs = [(L0, 0.1), (0.155, 0.1), (0.28, 0.065), (0.37, L1 - 0.37)]
    box(fig, xs[0][0], by, xs[0][1], bh, "CT crop", "50³, 1 mm", kind="ct", pad=0.008)
    box(fig, xs[1][0], by, xs[1][1], bh, "FMCIB", "published\nweights", kind="frozen_ct", pad=0.008)
    box(fig, xs[2][0], by, xs[2][1], bh, "4,096", "features", pad=0.008)
    box(fig, xs[3][0], by, xs[3][1], bh, "PCA → 16", "standardized,\nfit per fold", kind="trained", pad=0.008)
    for (x0, w), (x1, _) in zip(xs[:-1], xs[1:]):
        arrow(fig, (x0 + w, by + bh / 2), (x1, by + bh / 2))
    legend(fig, L0, by - 0.045, ["frozen_ct", "trained"], gap=0.2,
           labels={"frozen_ct": "pretrained, frozen", "trained": "fit on training patients"})
    fig.text(L0, by - 0.085, "16 components keep about 80% of the variance; the first one tracks tumor volume\n"
                             "(|r| = 0.74 with log volume).", fontsize=SIZE["caption"], color=COLOR["text2"],
             va="top", linespacing=1.35)

    # ---------- right: our crops ----------
    section_heading(fig, R0, R1, top - 0.005, "Our preprocessing: one crop per tumor", blue)
    n = len(views)
    pg = 0.02
    pw = (R1 - R0 - (n - 1) * pg) / n  # panel width (figure fraction)
    ph = pw * SLIDE_W_IN / SLIDE_H_IN  # square panels
    py = top - 0.075 - ph
    for i, (name, img) in enumerate(views):
        px = R0 + i * (pw + pg)
        fig.text(px, py + ph + 0.012, name, fontsize=SIZE["panel"], va="bottom")
        ax = fig.add_axes([px, py, pw, ph])
        ax.imshow(img, cmap="gray", vmin=lo, vmax=hi, interpolation="nearest")
        ax.set_xticks([]), ax.set_yticks([])
        for s in ax.spines.values():
            s.set_visible(False)
        # seed point = mask centroid = crop center
        ax.plot([c], [c], marker="+", ms=9, mew=1.2, color=COLOR["highlight"])
        ax.add_patch(Rectangle((-0.5, -0.5), crop.shape[0], crop.shape[0], fill=False, ec=COLOR["highlight"],
                               lw=1.5))
    fig.text(R0, py - 0.02, f"{args.patient}, middle slice per plane. Lung window (W {WINDOW_W} / L {WINDOW_L} HU), "
                            "+ = seed point.",
             fontsize=SIZE["caption"], color=COLOR["text2"], va="top")

    bullets(fig, R0, py - 0.1, [
        ("Seed", "centroid of the tumor mask (all 117 patients have one)"),
        ("Crop", "50 mm cube around the seed, resampled to 1 mm voxels;\noutside the scan filled with air"),
        ("Intensity", "(HU + 1024) / 3072, as in FMCIB's own preprocessing"),
        ("Tumor size", "kept, unlike our 64³ patches; 2 of 117 tumors are\nlarger than 50 mm and get cut off"),
    ], head_w=0.095, line=0.036)

    save(fig, args.out)


if __name__ == "__main__":
    main()
