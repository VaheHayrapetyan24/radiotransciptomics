"""
Metrics restricted to the genes that were significant on the test set.

NOTE — these numbers are DESCRIPTIVE ONLY. The genes are selected using the same
test predictions they are then scored on, so the metrics are biased upward by
construction and must not be reported as an estimate of generalisation.
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

import pandas as pd

from save_model_metrics import save_model_metrics
from utils.metrics import print_and_save_metrics_summary

logger = logging.getLogger(__name__)

OUT_SUBDIR = "significant_genes_descriptive"
NOTE = ("Selection-biased: genes were chosen as significant on this same test set. "
        "Descriptive only — not an estimate of generalisation.\n")


def postprocess(directory: Path) -> dict | None:
    directory = Path(directory)
    per_gene = pd.read_csv(directory / "trained_per_gene.csv", index_col="gene")
    sig_genes = per_gene.index[per_gene["significant"] & per_gene["pearson_r"].notna()].tolist()
    if not sig_genes:
        logger.info("No significant genes — skipping descriptive significant-gene metrics")
        return None

    preds_targets = pd.read_csv(directory / "test_predictions.csv", index_col="sample_id")
    preds_np = preds_targets[[f"Pred {g}" for g in sig_genes]].to_numpy()
    targets_np = preds_targets[[f"Target {g}" for g in sig_genes]].to_numpy()

    out_dir = directory / OUT_SUBDIR
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "README.txt").write_text(NOTE)

    _, _, metrics = save_model_metrics(
        output_dir=out_dir,
        preds_np=preds_np,
        targets_np=targets_np,
        sample_ids=preds_targets.index.tolist(),
        meta={"gene_names": sig_genes},
    )
    print_and_save_metrics_summary(metrics, output_dir=out_dir,
                                   split=f"test, {len(sig_genes)} significant genes (descriptive)")
    return metrics


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
    parser = argparse.ArgumentParser(description="Descriptive metrics on significant genes")
    parser.add_argument("--dir", type=str, required=True, help="Run (or fold) directory")
    postprocess(Path(parser.parse_args().dir))
