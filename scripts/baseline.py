"""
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
--exclude-groups drops named tokenizer groups from the set, e.g. the tissue-derived
clinical_pathology and clinical_genomics (not known before surgery).

Gene set: if gene_pretraining.checkpoint is set with restrict_hvg_to_vocab, HVGs
are picked from the pretrained vocabulary (as in train.py). If tcga_pca is
requested, they are also restricted to genes present in the TCGA file — for ALL
models of the run, so the models stay comparable.

    uv run python -m scripts.baseline
    uv run python -m scripts.baseline --feature-set clinical
    uv run python -m scripts.baseline --models ridge tcga_pca gse_pca --pca-components 20
    uv run python -m scripts.baseline --models ridge tcga_pca gse_pca \
        --exclude-groups clinical_pathology clinical_genomics
"""

from __future__ import annotations

import argparse
import hashlib
import logging
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.cross_decomposition import PLSRegression
from sklearn.linear_model import RidgeCV

from utils.config import DEFAULT_CONFIG, load_experiment_config, setup_logging
from utils.data.preprocessing import preprocess_split
from utils.data.tcga import TCGAAxes, pca_axes
from utils.evaluation.cross_validation import aggregate_folds, to_expression_scale
from utils.evaluation.metrics import print_and_save_metrics_summary, save_per_gene_and_sample_metrics
from utils.experiment import load_tabular_data, make_splits, pretrained_vocabulary
from utils.residual import FEATURE_SETS, RIDGE_ALPHAS, LowRankRidge, feature_idx

logger = logging.getLogger("baseline")

MODELS = ["ridge", "pls", "tcga_pca", "gse_pca"]


def make_model(name: str, args: argparse.Namespace, split: dict, tcga: TCGAAxes | None):
    if name == "ridge":
        return RidgeCV(alphas=RIDGE_ALPHAS, alpha_per_target=True)
    if name == "pls":
        return PLSRegression(n_components=args.pls_components, scale=False)
    if name == "tcga_pca":
        axes, tcga_explained_var = tcga.axes(split["gene_names"], args.pca_components)
        expression_train = split["expression_train"]
        gse_explained_var = float(((expression_train @ axes.T) ** 2).sum()
                                  / (expression_train ** 2).sum())
        logger.info(f"tcga_pca: {len(axes)} TCGA axes explain {tcga_explained_var:.1%} of TCGA and "
                    f"{gse_explained_var:.1%} of GSE-train variance")
        return LowRankRidge(axes)
    if name == "gse_pca":
        return LowRankRidge(pca_axes(split["expression_train"], args.pca_components))
    raise ValueError(name)


def get_candidate_genes(cfg: dict, tcga: TCGAAxes | None) -> set | None:
    """The pretrained vocabulary (with restrict_hvg_to_vocab), intersected with the TCGA
    genes when tcga_pca is run, so that all models of the run use the same genes."""
    candidates = None
    vocabulary = pretrained_vocabulary(cfg)
    if vocabulary is not None and (cfg.get("gene_pretraining") or {}).get("restrict_hvg_to_vocab", True):
        candidates = set(vocabulary)
        logger.info(f"Genes restricted to the pretrained vocabulary ({len(candidates)})")
    if tcga is not None:
        candidates = set(tcga.genes) if candidates is None else candidates & set(tcga.genes)
        logger.info(f"Genes restricted to those in the TCGA file → {len(candidates)} candidates")
    return candidates


def run_baseline_fold(model_name: str, args: argparse.Namespace, cfg: dict, data: dict,
                      split_idx, feature_cols: np.ndarray, candidate_genes: set | None,
                      tcga: TCGAAxes | None, fold_dir: Path) -> dict:
    idx_train, idx_val, idx_test = split_idx
    data_cfg = cfg["data"]
    fold_dir.mkdir(parents=True, exist_ok=True)

    # The baseline has no early stopping, so any val patients are used for training.
    idx_fit = np.concatenate([idx_train, idx_val]).astype(int)
    split = preprocess_split(
        data, idx_fit, np.array([], dtype=int), idx_test,
        radiomic_scaler=data_cfg.get("radiomic_scaler", "robust"),
        rnaseq_scaler=data_cfg.get("rnaseq_scaler", "standard"),
        n_hvg=data_cfg.get("n_hvg", 2000),
        cancer_gene_list_path=data_cfg.get("cancer_gene_list"),
        min_detected_frac=data_cfg.get("min_detected_frac", 0.0),
        candidate_genes=candidate_genes,
    )
    model = make_model(model_name, args, split, tcga)
    model.fit(split["features_train"][:, feature_cols], split["expression_train"])
    preds = np.asarray(model.predict(split["features_test"][:, feature_cols]))

    test_ids = [data["sample_ids"][i] for i in idx_test]
    per_gene_df, metrics = save_per_gene_and_sample_metrics(
        fold_dir / "trained_metrics", preds, split["expression_test"], test_ids, split["gene_names"])
    per_gene_df.to_csv(fold_dir / "trained_per_gene.csv", index=False, float_format="%.6f")
    print_and_save_metrics_summary(metrics, fold_dir, split=f"test ({model_name})")

    return {
        "test_metrics": metrics,
        "per_gene_df": per_gene_df,
        "fold_predictions": to_expression_scale(preds, split["expression_test"],
                                                split["expression_scaler"], test_ids,
                                                split["gene_names"]),
    }


def main():
    setup_logging()
    parser = argparse.ArgumentParser(description="Linear baselines on the train.py folds")
    parser.add_argument("--config", default=DEFAULT_CONFIG)
    parser.add_argument("--models", nargs="+", default=["ridge", "pls"], choices=MODELS)
    parser.add_argument("--feature-set", default="tokenizer", choices=FEATURE_SETS)
    parser.add_argument("--exclude-groups", nargs="+", default=[],
                        help="tokenizer groups to drop from the feature set")
    parser.add_argument("--run-name", default=None,
                        help="name of the output directory (default: built from the feature set)")
    parser.add_argument("--pls-components", type=int, default=2)
    parser.add_argument("--pca-components", type=int, default=20)
    parser.add_argument("--tcga", default="data/tcga_lung/tcga_lung_fpkm.npz",
                        help="TCGA matrix from scripts/preprocessing/prepare_tcga_rnaseq.py "
                             "(tcga_pca only)")
    args = parser.parse_args()

    cfg, _ = load_experiment_config(args.config)
    seed = cfg["project"].get("seed", 42)

    data = load_tabular_data(cfg)
    splits = make_splits(cfg, len(data["sample_ids"]), seed)

    feature_cols = feature_idx(cfg, data["feature_names"], args.feature_set,
                               exclude_groups=args.exclude_groups)
    logger.info(f"Using {len(feature_cols)} features: "
                f"{[data['feature_names'][i] for i in feature_cols]}")

    tcga = (TCGAAxes(args.tcga, cfg["data"].get("rnaseq_log_base", 10))
            if "tcga_pca" in args.models else None)
    candidate_genes = get_candidate_genes(cfg, tcga)

    run_name = args.run_name or (args.feature_set
                                 + "".join(f"-no_{group}" for group in args.exclude_groups))
    if len(run_name) > 120:  # keep the directory name within filesystem limits
        digest = hashlib.sha1(run_name.encode()).hexdigest()[:8]
        run_name = f"{args.feature_set}-excl{len(args.exclude_groups)}_{digest}"
    run_dir = (Path(cfg["training"].get("output_dir", "outputs"))
               / f"baseline_{run_name}_{int(time.time())}")
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "features.txt").write_text(
        "\n".join(data["feature_names"][i] for i in feature_cols) + "\n")
    summary = []
    for model_name in args.models:
        model_dir = run_dir / model_name
        fold_results = [
            run_baseline_fold(model_name, args, cfg, data, split_idx, feature_cols, candidate_genes,
                              tcga, model_dir / f"fold_{fold}")
            for fold, split_idx in enumerate(splits)]
        pooled = aggregate_folds(fold_results, model_dir, cfg, seed)
        pooled_metrics = pooled["metrics"]
        summary.append({"model": model_name, "feature_set": run_name,
                        "n_genes": len(pooled["per_gene_df"]),
                        "pooled_mean_gene_r": pooled_metrics["mean_per_gene_pearson"],
                        "pooled_median_gene_r": pooled_metrics["median_per_gene_pearson"],
                        "n_significant": pooled["n_significant"]})

    table = pd.DataFrame(summary)
    table.to_csv(run_dir / "comparison.csv", index=False, float_format="%.4f")
    logger.info("Baseline comparison:\n" + table.to_string(index=False, float_format="%.4f"))
    logger.info(f"Baseline results → {run_dir}")


if __name__ == "__main__":
    main()
