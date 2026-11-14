"""
TCGA lung RNA-seq (written by scripts/preprocessing/prepare_tcga_rnaseq.py), harmonised
like GSE103584 (detection floor → 0, then log_base(x + 1)), and the PCA gene axes
computed from it. Used by scripts/pretrain_gene_decoder.py, the low-rank head, the
clinical-residual offset and the tcga_pca baseline. See FEATURES.md.

  load_tcga_log : the harmonised matrix
  pca_axes      : top-k principal axes of a matrix
  TCGAAxes      : PCA axes of TCGA expression over a given gene list
"""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd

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
    archive = np.load(path, allow_pickle=False)
    expr = archive["expr"].astype(np.float64)
    genes = [str(gene) for gene in archive["genes"]]
    project = archive["project"].astype(str)

    floor = (float(archive["gse_min_detected"]) if detection_floor == "auto"
             else float(detection_floor))
    if floor > 0:
        frac_floored = float((expr[expr > 0] < floor).mean())
        expr = np.where(expr < floor, 0.0, expr)
        logger.info(f"TCGA detection floor {floor:.4g} FPKM: {frac_floored:.1%} of non-zero "
                    f"values set to 0")
    detected = expr > 0
    return np.log1p(expr) / np.log(log_base), detected, genes, project, floor


def pca_axes(Y: np.ndarray, k: int) -> np.ndarray:
    """Top-k principal axes (k × G) of column-centred Y."""
    Y_centered = Y - Y.mean(axis=0)
    _, _, right_singular_vectors = np.linalg.svd(Y_centered, full_matrices=False)
    return right_singular_vectors[:min(k, right_singular_vectors.shape[0])]


class TCGAAxes:
    """TCGA lung expression and its PCA axes over any gene list."""

    def __init__(self, path: str, log_base: float):
        expr, _, genes, project, _ = load_tcga_log(path, log_base)
        self.expr, self.genes = expr, genes
        self.gene_to_col = {gene: col for col, gene in enumerate(genes)}
        logger.info(f"TCGA axes: {expr.shape[0]} patients "
                    f"({pd.Series(project).value_counts().to_dict()}) × {len(genes)} genes")

    def axes(self, gene_names: list[str], k: int) -> tuple[np.ndarray, float]:
        """Axes (k × G) over ``gene_names`` (z-scored within TCGA) and the fraction of
        TCGA variance they explain."""
        tcga_z = self.expr[:, [self.gene_to_col[gene] for gene in gene_names]]
        tcga_z = (tcga_z - tcga_z.mean(axis=0)) / np.maximum(tcga_z.std(axis=0, ddof=1), 1e-6)
        W = pca_axes(tcga_z, k)
        explained = float(((tcga_z @ W.T) ** 2).sum() / (tcga_z ** 2).sum())
        return W, explained
