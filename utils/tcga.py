"""
tcga.py
─────────────────────────────────────────────────────────────────────────────
Loading the TCGA lung RNA-seq matrix written by
preprocessing/prepare_tcga_rnaseq.py, with the same harmonisation as GSE103584
(detection floor → 0, then log_base(x + 1)). Shared by pretrain_gene_decoder.py
and the TCGA-PCA baseline in baseline.py. See FEATURES.md.
"""

from __future__ import annotations

import logging

import numpy as np

logger = logging.getLogger(__name__)


def load_tcga_log(path: str, log_base: float, detection_floor: str | float = "auto"):
    """
    Returns (expr_log, detected, genes, project, floor):
      expr_log : (patients × genes) float64, log_base(FPKM + 1) after the floor
      detected : bool mask of values above the floor
      genes    : list of gene symbols
      project  : array of 'LUAD' / 'LUSC'
      floor    : the detection floor that was applied
    ``detection_floor='auto'`` uses the smallest detected GSE103584 value saved by
    the prepare script; 0 disables it.
    """
    z = np.load(path, allow_pickle=False)
    expr = z["expr"].astype(np.float64)
    genes = [str(g) for g in z["genes"]]
    project = z["project"].astype(str)

    floor = float(z["gse_min_detected"]) if detection_floor == "auto" else float(detection_floor)
    if floor > 0:
        frac = float((expr[expr > 0] < floor).mean())
        expr = np.where(expr < floor, 0.0, expr)
        logger.info(f"TCGA detection floor {floor:.4g} FPKM: {frac:.1%} of non-zero values set to 0")
    detected = expr > 0
    return np.log1p(expr) / np.log(log_base), detected, genes, project, floor
