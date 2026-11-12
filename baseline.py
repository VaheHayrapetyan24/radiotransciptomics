"""
baseline.py
─────────────────────────────────────────────────────────────────────────────
Linear baselines (sklearn) on exactly the same folds, gene selection, scaling
and tabular features as train.py. Use them as the reference point for the
transformer: if it does not beat these, the extra capacity is not helping.
See FEATURES.md ("Baselines").

Models
  ridge     : RidgeCV, alpha per gene chosen by efficient leave-one-out CV on train
  pls       : PLSRegression with --pls-components latent components
  tcga_pca  : low-rank head. The top --pca-components principal axes of TCGA lung
              expression (fold genes, z-scored within TCGA) are fixed; ridge
              predicts the patient's scores on them, which are projected back to
              all genes. This is the linear analogue of the pretrained gene decoder.
  gse_pca   : the same low-rank head with the axes fitted on the fold's GSE
              TRAIN patients. Control for tcga_pca: does TCGA's structure beat
              the cohort's own?

Feature sets (--feature-set)
  tokenizer : features in the enabled tokenizer groups = what the transformer sees (default)
  clinical  : only the enabled clinical_* groups (demographics, pathology,
              EGFR/KRAS/ALK) — how much is predictable without any imaging
  imaging   : enabled groups except clinical_* (semantic CT + radiomics)
  all       : every feature column

Gene set: if gene_pretraining.checkpoint is set with restrict_hvg_to_vocab, HVGs
are picked from the pretrained vocabulary (as in train.py). If tcga_pca is
requested, they are also restricted to genes present in the TCGA file — for ALL
models of the run, so the models stay comparable.

    python baseline.py
    python baseline.py --feature-set clinical
    python baseline.py --models ridge tcga_pca gse_pca --pca-components 20
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import argparse
import logging
import os
import time

import numpy as np
import pandas as pd
import torch
from sklearn.cross_decomposition import PLSRegression
from sklearn.linear_model import RidgeCV

from save_model_metrics import save_model_metrics
from train import aggregate_folds, load_config, significance_table, validate_config
from utils.data_utils import load_aligned_data, make_kfold_splits, make_single_split, preprocess_split
from utils.metrics import print_and_save_metrics_summary
from utils.pooled_eval import to_expression_scale
from utils.tcga import load_tcga_log
from utils.tokenizer import RadiomicTokenizer

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
                    datefmt="%H:%M:%S")
logger = logging.getLogger("baseline")

MODELS = ["ridge", "pls", "tcga_pca", "gse_pca"]
FEATURE_SETS = ["tokenizer", "clinical", "imaging", "all"]
RIDGE_ALPHAS = np.logspace(-2, 5, 15)


# ─────────────────────────────────────────────────────────────────────────────
# Models
# ─────────────────────────────────────────────────────────────────────────────

class LowRankRidge:
    """
    Y ≈ ridge(X) @ W, with W (k × G) fixed orthonormal gene axes.
    Training scores are Y_train @ W.T; predictions are projected back with W.
    """

    def __init__(self, axes: np.ndarray):
        self.W = axes
        self.ridge = RidgeCV(alphas=RIDGE_ALPHAS, alpha_per_target=True)

    def fit(self, X: np.ndarray, Y: np.ndarray):
        self.ridge.fit(X, Y @ self.W.T)
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        return self.ridge.predict(X) @ self.W


def pca_axes(Y: np.ndarray, k: int) -> np.ndarray:
    """Top-k principal axes (k × G) of column-centred Y."""
    Yc = Y - Y.mean(axis=0)
    _, _, vt = np.linalg.svd(Yc, full_matrices=False)
    return vt[:min(k, vt.shape[0])]


class TCGAAxes:
    """TCGA lung expression, harmonised like GSE (utils/tcga.py); PCA axes per gene list."""

    def __init__(self, path: str, log_base: float):
        expr, _, genes, project, _ = load_tcga_log(path, log_base)
        self.expr, self.genes = expr, genes
        self.col = {g: i for i, g in enumerate(genes)}
        logger.info(f"TCGA for tcga_pca: {expr.shape[0]} patients "
                    f"({pd.Series(project).value_counts().to_dict()}) × {len(genes)} genes")

    def axes(self, gene_names: list[str], k: int) -> tuple[np.ndarray, float]:
        """Axes over ``gene_names`` (z-scored within TCGA) and their explained variance."""
        x = self.expr[:, [self.col[g] for g in gene_names]]
        x = (x - x.mean(axis=0)) / np.maximum(x.std(axis=0, ddof=1), 1e-6)
        W = pca_axes(x, k)
        explained = float(((x @ W.T) ** 2).sum() / (x ** 2).sum())
        return W, explained


def make_model(name: str, args, p: dict, tcga: TCGAAxes | None):
    if name == "ridge":
        return RidgeCV(alphas=RIDGE_ALPHAS, alpha_per_target=True)
    if name == "pls":
        return PLSRegression(n_components=args.pls_components, scale=False)
    if name == "tcga_pca":
        W, ev = tcga.axes(p["gene_names"], args.pca_components)
        Yt = p["rna_train"]
        ev_gse = float(((Yt @ W.T) ** 2).sum() / (Yt ** 2).sum())
        logger.info(f"tcga_pca: {len(W)} TCGA axes explain {ev:.1%} of TCGA and "
                    f"{ev_gse:.1%} of GSE-train variance")
        return LowRankRidge(W)
    if name == "gse_pca":
        return LowRankRidge(pca_axes(p["rna_train"], args.pca_components))
    raise ValueError(name)


# ─────────────────────────────────────────────────────────────────────────────
# Features / genes
# ─────────────────────────────────────────────────────────────────────────────

def feature_idx(cfg: dict, feature_names: list[str], feature_set: str) -> np.ndarray:
    if feature_set == "all":
        return np.arange(len(feature_names))
    tok = RadiomicTokenizer(feature_names, cfg["tokenizer"]["feature_groups"], d_model=8)
    groups = [(n, idx) for n, idx in zip(tok.group_names, tok.group_indices)]
    if feature_set == "clinical":
        groups = [(n, idx) for n, idx in groups if n.startswith("clinical_")]
    elif feature_set == "imaging":
        groups = [(n, idx) for n, idx in groups if not n.startswith("clinical_")]
    if not groups:
        raise ValueError(f"No enabled tokenizer groups for feature set '{feature_set}'")
    logger.info(f"Feature set '{feature_set}': groups {[n for n, _ in groups]}")
    return np.array(sorted(i for _, idx in groups for i in idx), dtype=int)


def candidate_genes(cfg: dict, tcga: TCGAAxes | None) -> set | None:
    cand = None
    gcfg = cfg.get("gene_pretraining") or {}
    if gcfg.get("checkpoint") and gcfg.get("restrict_hvg_to_vocab", True):
        cand = set(torch.load(gcfg["checkpoint"], map_location="cpu", weights_only=False)["vocab"])
        logger.info(f"Genes restricted to the pretrained vocabulary ({len(cand)})")
    if tcga is not None:
        cand = set(tcga.genes) if cand is None else cand & set(tcga.genes)
        logger.info(f"Genes restricted to those in the TCGA file → {len(cand)} candidates")
    return cand


# ─────────────────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="Linear baselines on the train.py folds")
    parser.add_argument("--config", default="configs/config.yaml")
    parser.add_argument("--models", nargs="+", default=["ridge", "pls"], choices=MODELS)
    parser.add_argument("--feature-set", default="tokenizer", choices=FEATURE_SETS)
    parser.add_argument("--all-features", action="store_true", help="Same as --feature-set all")
    parser.add_argument("--pls-components", type=int, default=2)
    parser.add_argument("--pca-components", type=int, default=20)
    parser.add_argument("--tcga", default="data/tcga_lung/tcga_lung_fpkm.npz",
                        help="TCGA matrix from preprocessing/prepare_tcga_rnaseq.py (tcga_pca only)")
    args = parser.parse_args()
    args.config = str(Path(args.config).resolve())
    if args.all_features:
        args.feature_set = "all"

    cfg = load_config(args.config)
    validate_config(cfg)
    os.chdir(Path(__file__).resolve().parent)

    dcfg, icfg = cfg["data"], cfg.get("imaging", {}) or {}
    seed = cfg["project"].get("seed", 42)
    n_folds = int(cfg["training"].get("kfold", 1) or 1)
    train_frac, val_frac = dcfg.get("train_frac", 0.85), dcfg.get("val_frac", 0.0)
    log_base = dcfg.get("rnaseq_log_base", 10)

    data = load_aligned_data(
        ct_features_path=dcfg["ct_features_path"],
        radiomic_features_path=icfg["radiomics_csv"],
        rnaseq_path=dcfg["rnaseq_path"],
        patient_id_col=dcfg.get("sample_id_col", "Case ID"),
        log_base=log_base,
    )
    n = len(data["sample_ids"])
    splits = (make_kfold_splits(n, n_folds, train_frac, val_frac, seed) if n_folds > 1
              else [make_single_split(n, train_frac, val_frac, dcfg.get("test_frac", 0.15), seed)])

    feat_idx = feature_idx(cfg, data["radiomic_names"], args.feature_set)
    logger.info(f"Using {len(feat_idx)} features: {[data['radiomic_names'][i] for i in feat_idx]}")

    tcga = TCGAAxes(args.tcga, log_base) if "tcga_pca" in args.models else None
    cand = candidate_genes(cfg, tcga)

    run_dir = (Path(cfg["training"].get("output_dir", "outputs"))
               / f"baseline_{args.feature_set}_{int(time.time())}")
    summary = []
    for model_name in args.models:
        model_dir = run_dir / model_name
        fold_results = []
        for fold, (idx_train, idx_val, idx_test) in enumerate(splits):
            fold_dir = model_dir / f"fold_{fold}" if n_folds > 1 else model_dir
            fold_dir.mkdir(parents=True, exist_ok=True)

            # The baseline has no early stopping, so any val patients are used for training.
            idx_fit = np.concatenate([idx_train, idx_val]).astype(int)
            p = preprocess_split(
                data, idx_fit, np.array([], dtype=int), idx_test,
                radiomic_scaler=dcfg.get("radiomic_scaler", "robust"),
                rnaseq_scaler=dcfg.get("rnaseq_scaler", "standard"),
                n_hvg=dcfg.get("n_hvg", 2000),
                cancer_gene_list_path=dcfg.get("cancer_gene_list"),
                min_detected_frac=dcfg.get("min_detected_frac", 0.0),
                candidate_genes=cand,
            )
            model = make_model(model_name, args, p, tcga)
            model.fit(p["ct_train"][:, feat_idx], p["rna_train"])
            preds = np.asarray(model.predict(p["ct_test"][:, feat_idx]))

            meta = {"gene_names": p["gene_names"]}
            test_ids = [data["sample_ids"][i] for i in idx_test]
            per_gene_df, _, metrics = save_model_metrics(fold_dir / "trained_metrics", preds,
                                                         p["rna_test"], test_ids, meta)
            if n_folds == 1:
                per_gene_df = significance_table(per_gene_df, preds, p["rna_test"],
                                                 p["gene_names"], cfg, seed)
            per_gene_df.to_csv(fold_dir / "trained_per_gene.csv", index=False, float_format="%.6f")
            print_and_save_metrics_summary(metrics, fold_dir, split=f"test ({model_name})")

            fold_results.append({
                "test_metrics": metrics,
                "descriptive_sig_metrics": None,
                "per_gene_df": per_gene_df,
                "fold_predictions": to_expression_scale(preds, p["rna_test"], p["rnaseq_scaler"],
                                                        test_ids, p["gene_names"]),
                "best_val_score": float("nan"),
                "epochs_trained": -1,
            })

        if n_folds > 1:
            pooled = aggregate_folds(fold_results, model_dir, cfg, seed)
            pm = pooled["metrics"]
            summary.append({"model": model_name, "feature_set": args.feature_set,
                            "n_genes": len(pooled["per_gene_df"]),
                            "pooled_mean_gene_r": pm["mean_per_gene_pearson"],
                            "pooled_median_gene_r": pm["median_per_gene_pearson"],
                            "n_significant": pooled["n_significant"]})
        else:
            r = fold_results[0]
            summary.append({"model": model_name, "feature_set": args.feature_set,
                            "n_genes": len(r["per_gene_df"]),
                            "test_mean_gene_r": r["test_metrics"]["mean_per_gene_pearson"],
                            "n_significant": int(r["per_gene_df"]["significant"].sum())})

    table = pd.DataFrame(summary)
    table.to_csv(run_dir / "comparison.csv", index=False, float_format="%.4f")
    logger.info("Baseline comparison:\n" + table.to_string(index=False, float_format="%.4f"))
    logger.info(f"Baseline results → {run_dir}")


if __name__ == "__main__":
    main()
