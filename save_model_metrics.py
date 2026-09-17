import logging
from pathlib import Path

import numpy as np
import pandas as pd

from utils.metrics import compute_metrics

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("save_model_metrics")

def get_per_gene_metrics(
        preds_np: np.ndarray,
        targets_np: np.ndarray, 
        meta: dict,
    ) -> tuple[pd.DataFrame, dict]:
    test_metrics = compute_metrics(preds_np, targets_np, meta["gene_names"])
    
    per_gene_df = pd.DataFrame(
        {
            "gene": meta["gene_names"],
            "pearson_r": test_metrics["per_gene_pearson"],
            "spearman_r": test_metrics["per_gene_spearman"],
            "r2": test_metrics["per_gene_r2"],
        }
    )

    return per_gene_df, test_metrics

def save_model_metrics(
    output_dir: Path,
    preds_np: np.ndarray,
    targets_np: np.ndarray,
    sample_ids: list[str],
    meta: dict,
):
    output_dir.mkdir(parents=True, exist_ok=True)


    # ── Per-gene metrics CSV ─────────────────────────────────────────────────────────
    per_gene_csv = output_dir / "per_gene_metrics.csv"

    per_gene_df, test_metrics = get_per_gene_metrics(
        preds_np=preds_np,
        targets_np=targets_np,
        meta=meta,
    )

    # Sort by Pearson r descending so best-predicted genes are at the top
    per_gene_df = per_gene_df.sort_values("pearson_r", ascending=False).reset_index(
        drop=True
    )
    per_gene_df.to_csv(str(per_gene_csv), index=False, float_format="%.6f")
    logger.info(f"Per-gene metrics saved → {per_gene_csv}  ({len(per_gene_df)} genes)")

    # Per-sample Pearson is indexed by patient, not gene — save separately
    per_sample_csv = output_dir / "per_sample_metrics.csv"
    per_sample_df = pd.DataFrame(
        {
            "sample_id": sample_ids,
            "pearson_r": test_metrics["per_sample_pearson"],
        }
    )
    per_sample_df = per_sample_df.sort_values("pearson_r", ascending=False).reset_index(
        drop=True
    )
    per_sample_df.to_csv(str(per_sample_csv), index=False, float_format="%.6f")
    logger.info(
        f"Per-sample metrics saved → {per_sample_csv}  ({len(per_sample_df)} samples)"
    )

    return per_gene_df, per_sample_df, test_metrics
