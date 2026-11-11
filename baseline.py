"""
baseline.py
─────────────────────────────────────────────────────────────────────────────
Linear baselines (sklearn) on exactly the same folds, gene selection, scaling
and tabular features as train.py. Use them as the reference point for the
transformer: if it does not beat these, the extra capacity is not helping.

  ridge : RidgeCV, alpha chosen by efficient leave-one-out CV on the training split,
          one alpha per gene
  pls   : PLSRegression with --pls-components latent components

Only tabular features are used (no CT patches). By default these are the features
in the enabled tokenizer groups, i.e. what the transformer sees; --all-features
uses every feature column.

    python baseline.py
    python baseline.py --models ridge --all-features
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
from sklearn.cross_decomposition import PLSRegression
from sklearn.linear_model import RidgeCV

from save_model_metrics import save_model_metrics
from train import aggregate_folds, load_config, significance_table, validate_config
from utils.data_utils import load_aligned_data, make_kfold_splits, make_single_split, preprocess_split
from utils.metrics import print_and_save_metrics_summary
from utils.pooled_eval import to_expression_scale
from utils.tokenizer import RadiomicTokenizer

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
                    datefmt="%H:%M:%S")
logger = logging.getLogger("baseline")


def make_model(name: str, pls_components: int):
    if name == "ridge":
        return RidgeCV(alphas=np.logspace(-2, 5, 15), alpha_per_target=True)
    if name == "pls":
        return PLSRegression(n_components=pls_components, scale=False)
    raise ValueError(name)


def tokenizer_feature_idx(cfg: dict, feature_names: list[str]) -> np.ndarray:
    tok = RadiomicTokenizer(feature_names, cfg["tokenizer"]["feature_groups"], d_model=8)
    return np.array(sorted(i for group in tok.group_indices for i in group), dtype=int)


def main():
    parser = argparse.ArgumentParser(description="Linear baselines on the train.py folds")
    parser.add_argument("--config", default="configs/config.yaml")
    parser.add_argument("--models", nargs="+", default=["ridge", "pls"], choices=["ridge", "pls"])
    parser.add_argument("--pls-components", type=int, default=2)
    parser.add_argument("--all-features", action="store_true")
    args = parser.parse_args()
    args.config = str(Path(args.config).resolve())

    cfg = load_config(args.config)
    validate_config(cfg)
    os.chdir(Path(__file__).resolve().parent)

    dcfg, icfg = cfg["data"], cfg.get("imaging", {}) or {}
    seed = cfg["project"].get("seed", 42)
    n_folds = int(cfg["training"].get("kfold", 1) or 1)
    train_frac, val_frac = dcfg.get("train_frac", 0.85), dcfg.get("val_frac", 0.0)

    data = load_aligned_data(
        ct_features_path=dcfg["ct_features_path"],
        radiomic_features_path=icfg["radiomics_csv"],
        rnaseq_path=dcfg["rnaseq_path"],
        patient_id_col=dcfg.get("sample_id_col", "Case ID"),
        log_base=dcfg.get("rnaseq_log_base", 10),
    )
    n = len(data["sample_ids"])
    splits = (make_kfold_splits(n, n_folds, train_frac, val_frac, seed) if n_folds > 1
              else [make_single_split(n, train_frac, val_frac, dcfg.get("test_frac", 0.15), seed)])

    feat_idx = (np.arange(len(data["radiomic_names"])) if args.all_features
                else tokenizer_feature_idx(cfg, data["radiomic_names"]))
    logger.info(f"Using {len(feat_idx)} features: {[data['radiomic_names'][i] for i in feat_idx]}")

    run_dir = Path(cfg["training"].get("output_dir", "outputs")) / f"baseline_{int(time.time())}"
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
            )
            model = make_model(model_name, args.pls_components)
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
            aggregate_folds(fold_results, model_dir, cfg, seed)
    logger.info(f"Baseline results → {run_dir}")


if __name__ == "__main__":
    main()
