"""
Slide figure: what the dataset contains, shown for one example patient.

Left: one CT slice in the lung window with the DICOM SEG tumor mask overlaid, a zoom on the
nodule, and a few facts about the series. Right: tumor RNA-seq (GEO GSE103584) as a heatmap
of the most variable genes across all RNA-seq patients, with the example patient outlined,
and the example patient's raw values for a few known genes.

Heatmap details:
- NA (below the detection limit) is set to 0, then log10(x+1).
- Genes: detected in every patient, median raw value >= 10, small-RNA families (SNOR*,
  SCARNA*, MIR*, RNU*, RN7*, SNHG*, LOC*) dropped; ranked by the 90th-10th percentile gap
  of log10(x+1); top --n-genes kept.
- Each gene z-scored across patients and clipped to +-2.5.
- Rows and columns ordered by hierarchical clustering (SciPy, average linkage,
  distance = 1 - Pearson r). Only the order changes.

The SEG is matched to the CT by slice position (z), not by Frame of Reference UID, because
the two UIDs differ in this dataset.

    uv run python -m scripts.figures.dataset_overview_slide
    uv run python -m scripts.figures.dataset_overview_slide --patient R01-004 --slice 120

--ct-dir and --seg-dir default to the extracted TCIA folders next to the repo.
Writes outputs/dataset_overview_slide.png and .svg. Style: scripts/figures/style.py.
"""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pydicom
from matplotlib.colors import LinearSegmentedColormap, to_rgb
from matplotlib.patches import Rectangle
from scipy.cluster.hierarchy import leaves_list, linkage

from scripts.figures.style import COLOR, MARGIN_X, MONO, SIZE, new_slide, save, section_heading, slide_title

TCIA_ROOT = Path("../manifest-1622561851074/NSCLC Radiogenomics")
SMALL_RNA = r"^(SNOR|SCARNA|MIR|RNU|RN7|SNHG|LOC)"
TABLE_GENES = ["EGFR", "KRAS", "TP53", "NAPSA", "SFTPC", "MKI67", "NKX2-1"]
WINDOW = (-700, 1500)  # lung window: level, width (HU)


def find_series(patient, name_part):
    hits = sorted(TCIA_ROOT.glob(f"{patient}/*/*{name_part}*"))
    if not hits:
        raise SystemExit(f"no '{name_part}' series for {patient} under {TCIA_ROOT}; extract it from R01-xxx.zip or pass the path")
    return hits[0]


def load_ct_and_mask(ct_dir, seg_dir, instance):
    cts = [pydicom.dcmread(p) for p in Path(ct_dir).glob("*.dcm")]
    ct = next(c for c in cts if int(c.InstanceNumber) == instance)
    z = round(float(ct.ImagePositionPatient[2]), 2)
    hu = ct.pixel_array * float(ct.RescaleSlope) + float(ct.RescaleIntercept)
    seg = pydicom.dcmread(next(Path(seg_dir).glob("*.dcm")))
    frames = seg.pixel_array if seg.pixel_array.ndim == 3 else seg.pixel_array[None]
    zs = [round(float(f.PlanePositionSequence[0].ImagePositionPatient[2]), 2) for f in seg.PerFrameFunctionalGroupsSequence]
    mask = frames[zs.index(z)].astype(bool) if z in zs else np.zeros_like(hu, bool)
    if not mask.any():
        raise SystemExit(f"slice {instance} has no mask; mask slices: "
                         f"{sorted(int(c.InstanceNumber) for c in cts if round(float(c.ImagePositionPatient[2]), 2) in {zs[i] for i in range(len(zs)) if frames[i].any()})}")
    facts = {
        "n_slices": len(cts),
        "shape": (ct.Rows, ct.Columns),
        "voxel": (*map(float, ct.PixelSpacing), float(ct.SliceThickness)),
        "mask_slices": int(sum(f.any() for f in frames)),
    }
    level, width = WINDOW
    img = np.clip((hu - (level - width / 2)) / width, 0, 1)
    return img, mask, facts


def heatmap_matrix(rna, n_genes):
    x = np.log10(rna.fillna(0) + 1)
    keep = rna.notna().all(axis=1) & (rna.median(axis=1) >= 10) & ~rna.index.str.match(SMALL_RNA)
    xk = x[keep]
    top = (xk.quantile(0.9, axis=1) - xk.quantile(0.1, axis=1)).sort_values(ascending=False).index[:n_genes]
    h = x.loc[top]
    h = h.sub(h.mean(axis=1), axis=0).div(h.std(axis=1), axis=0).clip(-2.5, 2.5)
    h = h.iloc[leaves_list(linkage(h.values, "average", metric="correlation"))]
    return h[h.columns[leaves_list(linkage(h.values.T, "average", metric="correlation"))]]


def image_panel(fig, rect, img, mask, title, box=None):
    ax = fig.add_axes(rect)
    ax.imshow(img, cmap="gray", interpolation="nearest")
    overlay = np.zeros((*mask.shape, 4))
    overlay[mask] = [*to_rgb(COLOR["mask"]), 0.45]
    ax.imshow(overlay, interpolation="nearest")
    ax.contour(mask, levels=[0.5], colors=COLOR["mask"], linewidths=1.0)
    ax.axis("off")
    ax.set_title(title, fontsize=SIZE["panel"], loc="left", pad=4)
    if box:
        ax.add_patch(Rectangle(box[:2], box[2], box[3], fill=False, ec=COLOR["highlight"], lw=1.5))
    return ax


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--patient", default="R01-003")
    ap.add_argument("--slice", type=int, default=146, help="CT InstanceNumber (Weasis frame number)")
    ap.add_argument("--ct-dir", help="CT series folder (default: the patient's THIN LUNG WINDOW series)")
    ap.add_argument("--seg-dir", help="SEG series folder (default: the patient's 3D Slicer segmentation)")
    ap.add_argument("--rnaseq", default="data/GSE103584_R01_NSCLC_RNAseq.txt")
    ap.add_argument("--features", default="data/ct_semantic_clinical_features.csv")
    ap.add_argument("--n-genes", type=int, default=25)
    ap.add_argument("--out", default="outputs/dataset_overview_slide")
    ap.add_argument("--no-title", action="store_true", help="leave out the title and subtitle")
    args = ap.parse_args()
    pid = args.patient

    img, mask, facts = load_ct_and_mask(args.ct_dir or find_series(pid, "LUNG WINDOW"),
                                        args.seg_dir or find_series(pid, "segmentation"), args.slice)
    rna = pd.read_csv(args.rnaseq, sep="\t", index_col=0)
    if pid not in rna.columns:
        raise SystemExit(f"{pid} has no RNA-seq")
    h = heatmap_matrix(rna, args.n_genes)
    feat = pd.read_csv(args.features).set_index("Case ID").reindex(h.columns)
    hist = np.where(feat.histology_adeno == 1, COLOR["adeno"], np.where(feat.histology_squamous == 1, COLOR["squamous"], COLOR["nos"]))

    fig = new_slide()
    top = slide_title(
        fig, "NSCLC Radiogenomics: what the dataset contains",
        f"Pre-surgery chest CT, tumor segmentations and RNA-seq of the resected tumor"
        f" (not every patient has all of them).  Example patient: {pid}",
        show=not args.no_title,
    )

    # ---- left: CT + tumor segmentation ----
    left_x1 = 0.47
    section_heading(fig, MARGIN_X, left_x1, top - 0.005, "CT + tumor segmentation", COLOR["ct"])
    ys, xs = np.nonzero(mask)
    cy, cx, r = int(ys.mean()), int(xs.mean()), 36
    zoom = (slice(cy - r, cy + r), slice(cx - r, cx + r))
    img_top = top - 0.075
    image_panel(fig, [MARGIN_X, img_top - 0.445, 0.25, 0.445], img, mask,
                f"Axial slice {args.slice} / {facts['n_slices']} (lung window)", box=(cx - r, cy - r, 2 * r, 2 * r))
    image_panel(fig, [0.29, img_top - 0.30, 0.17, 0.30], img[zoom], mask[zoom], "Zoom: segmented nodule")
    vx = facts["voxel"]
    rows = [("Modality", "CT chest, DICOM"),
            ("Slices", f"{facts['n_slices']} × {facts['shape'][0]}×{facts['shape'][1]} px"),
            ("Voxel size", f"{vx[0]:.2f} × {vx[1]:.2f} × {vx[2]:.2f} mm"),
            ("Mask", f"DICOM SEG, {facts['mask_slices']} slices"),
            ("Also", "PET/CT (subset)")]
    for i, (k, v) in enumerate(rows):
        y = img_top - 0.36 - i * 0.045
        fig.text(0.29, y, k, fontsize=SIZE["body"], color=COLOR["text2"], va="center")
        fig.text(0.355, y, v, fontsize=SIZE["body"], va="center")
    fig.text(MARGIN_X, img_top - 0.465, "Green = tumor mask · yellow box = zoom region",
             fontsize=SIZE["caption"], color=COLOR["text2"], va="top")

    # ---- right: tumor RNA-seq ----
    rx0, rx1 = 0.52, 1 - MARGIN_X
    section_heading(fig, rx0, rx1, top - 0.005, "Tumor RNA-seq (GEO GSE103584)", COLOR["rna"])
    na = rna.isna().mean().mean()
    fig.text(rx0, top - 0.05, f"{rna.shape[0]:,} genes per tumor  ·  {na * 100:.0f}% of values below the detection limit (NA),"
             " which we set to 0", fontsize=SIZE["caption"], color=COLOR["text2"], va="center")

    hx0, hw = rx0 + 0.07, 0.30
    strip_y = top - 0.10
    hm_top, hm_h = strip_y - 0.012, 0.40
    ax_s = fig.add_axes([hx0, strip_y, hw, 0.022])
    ax_s.imshow([[to_rgb(c) for c in hist]], aspect="auto", interpolation="nearest")
    ax_s.axis("off")
    fig.text(hx0 - 0.004, strip_y + 0.011, "Histology", fontsize=SIZE["tick"], color=COLOR["text2"], ha="right", va="center")

    ax_h = fig.add_axes([hx0, hm_top - hm_h, hw, hm_h])
    cmap = LinearSegmentedColormap.from_list("div", [COLOR["heat_low"], COLOR["mid"], COLOR["heat_high"]])
    im = ax_h.imshow(h.values, aspect="auto", cmap=cmap, vmin=-2.5, vmax=2.5, interpolation="nearest")
    ax_h.set_yticks(range(len(h)))
    ax_h.set_yticklabels(h.index, fontsize=SIZE["tick"], style="italic")
    ax_h.set_xticks([])
    ax_h.tick_params(length=0, pad=2)
    for s in ax_h.spines.values():
        s.set_visible(False)
    j = list(h.columns).index(pid)
    ax_h.add_patch(Rectangle((j - 0.5, -0.5), 1, len(h), fill=False, ec=COLOR["highlight"], lw=0.8, clip_on=False))
    ax_h.text(j, len(h) - 0.2, f"▲ {pid}", ha="center", va="top", fontsize=SIZE["caption"], weight="bold")
    fig.text(hx0 + hw / 2, hm_top - hm_h - 0.055,
             f"{len(h)} most variable genes × patients, ordered by expression similarity · log10(x+1), z-scored per gene",
             fontsize=SIZE["caption"], color=COLOR["text2"], ha="center", va="center")

    # legends: colorbar + histology
    lx = hx0 + hw + 0.015
    cax = fig.add_axes([lx, hm_top - 0.17, 0.008, 0.17])
    cb = fig.colorbar(im, cax=cax, ticks=[-2, 0, 2])
    cb.outline.set_visible(False)
    cb.ax.tick_params(labelsize=SIZE["tick"], length=0)
    cb.set_label("z-score", fontsize=SIZE["tick"], color=COLOR["text2"])
    for i, (key, lab) in enumerate([("adeno", "Adeno"), ("squamous", "Squamous"), ("nos", "NOS")]):
        y = hm_top - 0.24 - i * 0.04
        fig.add_artist(Rectangle((lx, y - 0.01), 0.012, 0.02, color=COLOR[key], transform=fig.transFigure))
        fig.text(lx + 0.017, y, lab, fontsize=SIZE["caption"], va="center")

    # raw values for the example patient (one row, genes as headers)
    ty = 0.17
    fig.text(rx0, ty, f"Raw values for {pid} (as in the GEO file)", fontsize=SIZE["body"], weight="bold", va="center")
    cw = (rx1 - rx0) / len(TABLE_GENES)
    fig.add_artist(Rectangle((rx0 - 0.004, ty - 0.125), rx1 - rx0 + 0.004, 0.05, color=COLOR["highlight"], alpha=0.18, lw=0,
                             transform=fig.transFigure))
    for k, g in enumerate(TABLE_GENES):
        v = rna.loc[g, pid]
        fig.text(rx0 + k * cw, ty - 0.05, g, fontsize=SIZE["body"], color=COLOR["text2"], style="italic", weight="bold", va="center")
        fig.text(rx0 + k * cw, ty - 0.10, "NA → 0" if pd.isna(v) else f"{v:,.2f}", fontsize=SIZE["body"], family=MONO, va="center")

    save(fig, args.out)


if __name__ == "__main__":
    main()
