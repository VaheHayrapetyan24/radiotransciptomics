"""
Slide figure: Models: Low-rank Baseline, step 1. How the 20 gene axes are made from the training
patients' own expression (the gse_pca baseline, thesis section "Low-rank baseline").

Left: the four steps, as in scripts/baseline.py (gse_pca) and utils/data/tcga.py (pca_axes): the fold's
training patients -> the fold's 2,000 HVGs -> z-score per gene on the training patients -> PCA, keep the
top 20 axes (W, 20 x G). Right: what the axes capture, recomputed here for fold 1 with the same
preprocessing as the baseline (sweep_configs/preop/s4_preop_semoffset_gse.yaml): variance explained per
axis, and the fold's training patients on axes 1 and 2 coloured by histology. Histology only colours the
points: it is not a model input.

    uv run python -m scripts.figures.models_baseline_axes_slide

Writes outputs/models_baseline_axes_slide.png and .svg. Style: scripts/figures/style.py.
"""

import argparse

import numpy as np
import pandas as pd
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

from scripts.baseline import get_candidate_genes
from scripts.figures.style import COLOR, MARGIN_X, SIZE, new_slide, save, section_heading, slide_title
from utils.config import load_experiment_config
from utils.data.preprocessing import preprocess_split
from utils.experiment import load_tabular_data, make_splits

CONFIG = "sweep_configs/preop/s4_preop_semoffset_gse.yaml"  # the baseline's data settings and folds
FEATURES_CSV = "data/ct_semantic_clinical_features.csv"  # histology, for colouring only
K, N_BARS, FOLD = 20, 30, 0


def step_box(fig, x0, x1, y_top, h, num, title, detail, edge):
    fig.add_artist(
        FancyBboxPatch((x0, y_top - h), x1 - x0, h, boxstyle="round,pad=0,rounding_size=0.008", fc="white",
                       ec=edge, lw=1.2, transform=fig.transFigure, mutation_aspect=11.02 / 6.2)
    )
    fig.text(x0 + 0.012, y_top - 0.018, num, fontsize=SIZE["section"], weight="bold", color=edge, va="top")
    fig.text(x0 + 0.04, y_top - 0.02, title, fontsize=SIZE["body"], weight="bold", va="top")
    fig.text(x0 + 0.04, y_top - 0.055, detail, fontsize=SIZE["caption"], color=COLOR["text2"], va="top",
             linespacing=1.3)


def axes_data():
    """Fold FOLD's training expression, preprocessed exactly as in the gse_pca baseline."""
    cfg, _ = load_experiment_config(CONFIG)
    d = cfg["data"]
    data = load_tabular_data(cfg)
    idx_train, idx_val, idx_test = make_splits(cfg, len(data["sample_ids"]), cfg["project"].get("seed", 42))[FOLD]
    idx_fit = np.concatenate([idx_train, idx_val]).astype(int)
    split = preprocess_split(
        data, idx_fit, np.array([], dtype=int), idx_test,
        radiomic_scaler=d.get("radiomic_scaler", "robust"), rnaseq_scaler=d.get("rnaseq_scaler", "standard"),
        n_hvg=d.get("n_hvg", 2000), cancer_gene_list_path=d.get("cancer_gene_list"),
        min_detected_frac=d.get("min_detected_frac", 0.0), candidate_genes=get_candidate_genes(cfg, None))
    y = split["expression_train"] - split["expression_train"].mean(axis=0)
    _, sv, vt = np.linalg.svd(y, full_matrices=False)  # = utils.data.tcga.pca_axes
    var = sv**2 / (sv**2).sum()
    ids = [data["sample_ids"][i] for i in idx_fit]
    feat = pd.read_csv(FEATURES_CSV).set_index("Case ID").reindex(ids)
    histology = np.where(feat.histology_adeno == 1, "adeno", np.where(feat.histology_squamous == 1, "squamous", "nos"))
    return y.shape, var, y @ vt[:2].T, histology


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default="outputs/models_baseline_axes_slide")
    ap.add_argument("--no-title", action="store_true", help="leave out the title and subtitle")
    args = ap.parse_args()

    (n_train, n_genes), var, scores, histology = axes_data()
    explained = var[:K].sum()
    print(f"fold {FOLD + 1}: {n_train} training patients × {n_genes} genes; {K} axes explain {explained:.1%}")

    fig = new_slide()
    top = slide_title(fig, "Models: Low-rank Baseline",
                      "Step 1: gene axes from the training patients' expression, fixed before the regression",
                      show=not args.no_title, underline=COLOR["m_baseline"])
    L0, L1, R0, R1 = MARGIN_X, 0.45, 0.5, 1 - MARGIN_X
    green = COLOR["rna"]

    # ---------- steps ----------
    section_heading(fig, L0, L1, top - 0.005, "From expression to 20 gene axes", green)
    steps = [
        ("Training patients' RNA-seq", f"≈ {n_train} GSE103584 tumors per fold;\nthe fold's test patients are never used"),
        ("Keep the fold's genes", "the 2,000 most variable genes,\nselected on the training patients"),
        ("Standardize each gene", "z-score with the training patients'\nmean and standard deviation"),
        ("PCA, keep the top 20 axes", "W (20 × genes): each axis is a weighted set of\ngenes that rise and fall together"),
    ]
    h, gap = 0.105, 0.03
    y = top - 0.045
    for i, (t, d) in enumerate(steps):
        step_box(fig, L0, L1, y, h, str(i + 1), t, d, green)
        if i < len(steps) - 1:
            fig.add_artist(FancyArrowPatch((L0 + 0.02, y - h), (L0 + 0.02, y - h - gap), arrowstyle="-|>",
                                           mutation_scale=8, color=COLOR["text2"], lw=1.2, transform=fig.transFigure))
        y -= h + gap
    fig.text(L0, y - 0.005,
             "Why not TCGA: axes from 1,017 TCGA tumors (9× more) predicted worse\n"
             "(mean r 0.160 vs 0.170). The training patients' axes come from the same\n"
             "cohort and platform as the expression we predict.",
             fontsize=SIZE["body"], va="top", linespacing=1.35)
    fig.text(L0, y - 0.13, "Tested k = 5 to 50 axes: mean r changed by at most 0.003, so k = 20 was kept.",
             fontsize=SIZE["caption"], color=COLOR["text2"], va="top")

    # ---------- what the axes capture ----------
    section_heading(fig, R0, R1, top - 0.005, "What the axes capture", green)
    ax1 = fig.add_axes([R0 + 0.03, 0.47, 0.20, 0.24])
    x = np.arange(1, N_BARS + 1)
    ax1.bar(x, var[:N_BARS] * 100, width=0.75, color=[green if i <= K else "#c8c8c8" for i in x])
    ax1.set_xlabel("axis", fontsize=SIZE["caption"], color=COLOR["text2"])
    ax1.set_ylabel("% of variance", fontsize=SIZE["caption"], color=COLOR["text2"])
    ax1.set_xticks([1, 10, 20, 30])
    ax1.tick_params(labelsize=SIZE["tick"], colors=COLOR["text2"], length=2)
    for s in ("top", "right"):
        ax1.spines[s].set_visible(False)
    fig.text(R0, 0.755, "Variance explained per axis", fontsize=SIZE["panel"], va="bottom")
    ax1.text(0.97, 0.95, f"top 20 axes:\n{explained:.0%} of the variance", transform=ax1.transAxes, ha="right",
             va="top", fontsize=SIZE["caption"])

    ax2 = fig.add_axes([R0 + 0.29, 0.47, 0.18, 0.24])
    for lab, name in [("nos", "Other"), ("adeno", "Adenocarcinoma"), ("squamous", "Squamous cell")]:
        m = histology == lab
        ax2.scatter(scores[m, 0], scores[m, 1], s=9, color=COLOR[lab], alpha=0.85, lw=0, label=name)
    ax2.set_xlabel("axis 1", fontsize=SIZE["caption"], color=COLOR["text2"], labelpad=2)
    ax2.set_ylabel("axis 2", fontsize=SIZE["caption"], color=COLOR["text2"])
    ax2.set_xticks([]); ax2.set_yticks([])
    for s in ("top", "right"):
        ax2.spines[s].set_visible(False)
    handles, labels = ax2.get_legend_handles_labels()
    ax2.legend(handles[1:] + handles[:1], labels[1:] + labels[:1], fontsize=SIZE["caption"], frameon=False,
               markerscale=1.8, loc="upper center", bbox_to_anchor=(0.36, -0.12), ncol=3, handletextpad=0.2,
               columnspacing=0.6)
    fig.text(R0 + 0.255, 0.755, f"{n_train} training patients on axes 1 and 2", fontsize=SIZE["panel"],
             va="bottom")

    fig.text(R0, 0.37,
             "Axis 1 separates adenocarcinoma from squamous cell carcinoma without being told\n"
             "the histology: the axes follow real tumor biology.",
             fontsize=SIZE["body"], va="top", linespacing=1.35)
    fig.text(R0, 0.27,
             "Shown for fold 1. Each fold computes its own axes from its own training patients,\n"
             "so the axes are never fitted on the patients they are tested on. Histology only colors\n"
             "the points here; it is not a model input.",
             fontsize=SIZE["caption"], color=COLOR["text2"], va="top", linespacing=1.3)

    save(fig, args.out)


if __name__ == "__main__":
    main()
