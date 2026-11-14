"""
Side-by-side evaluation of finished runs (train.py or scripts/baseline.py) on the same
patients and genes. No training: it reads each run's pooled out-of-fold predictions.

For each run (on the genes and patients shared by all runs):
  pooled mean / median per-gene Pearson r, Spearman, R², share of genes with r > 0 and
  r > 0.5, the fold-mean r (each gene's r averaged over the 5 test folds, as HE2RNA
  reports it), significant genes (Holm–Šidák, from the run's own pooled permutation
  test), the smallest significant and largest non-significant r, and genes with r > 0.20 (HE2RNA's lung R_sign).
For each pair: difference in mean per-gene r with a paired within-fold patient
bootstrap CI, and the share of genes the first model improves.

    uv run python -m scripts.compare_models \
        --run baseline=outputs/baseline_clinical_1794489420/tcga_pca \
        --run transformer=outputs/run_1794645052 \
        --run lowrank_fmcib=outputs/run_1794508104

Writes outputs/comparison_<ts>/{summary.csv, pairwise.csv, per_gene.csv, report.txt}.
"""

from __future__ import annotations

import argparse
import itertools
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

from utils.evaluation.cross_validation import pooled_gene_r, within_fold_bootstrap
from utils.evaluation.metrics import compute_metrics

HE2RNA_LUNG_R_SIGN = 0.20


def load_run(path: Path) -> dict:
    pooled = pd.read_csv(path / "pooled" / "pooled_test_predictions.csv")
    pred_cols = [c for c in pooled.columns if c.startswith("Pred ")]
    genes = [c[len("Pred "):] for c in pred_cols]
    per_gene = pd.read_csv(path / "pooled" / "pooled_per_gene.csv").set_index("gene")
    cv_per_gene = pd.read_csv(path / "cv_per_gene.csv").set_index("gene")
    return {
        "sample_ids": pooled["sample_id"].tolist(),
        "fold_of": pooled["fold"].to_numpy(),
        "preds": pd.DataFrame(pooled[pred_cols].to_numpy(), columns=genes),
        "targets": pd.DataFrame(pooled[[f"Target {g}" for g in genes]].to_numpy(), columns=genes),
        "per_gene": per_gene,
        "cv_per_gene": cv_per_gene,
    }


def sidak_r_threshold(n: int, n_genes: int, df_lost: int, alpha: float = 0.05) -> float:
    """Smallest r passing the first (strictest) Holm–Šidák step, one-sided t-test approximation."""
    p_star = 1 - (1 - alpha) ** (1 / n_genes)
    df = n - df_lost
    t = stats.t.isf(p_star, df)
    return float(t / np.sqrt(df + t * t))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--run", action="append", required=True, metavar="NAME=PATH")
    parser.add_argument("--n-bootstrap", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out", default=None)
    args = parser.parse_args()

    runs = {}
    for item in args.run:
        name, path = item.split("=", 1)
        runs[name] = load_run(Path(path))
    names = list(runs)
    first = runs[names[0]]

    # same patients in the same fold order, genes shared by every run
    for name in names[1:]:
        if runs[name]["sample_ids"] != first["sample_ids"] or not np.array_equal(
                runs[name]["fold_of"], first["fold_of"]):
            raise SystemExit(f"{name}: patients or folds differ from {names[0]}")
    genes = [g for g in first["preds"].columns if all(g in runs[n]["preds"].columns for n in names)]
    fold_of = first["fold_of"]
    targets = first["targets"][genes].to_numpy()
    for name in names[1:]:
        max_diff = np.abs(runs[name]["targets"][genes].to_numpy() - targets).max()
        if max_diff > 1e-4:
            raise SystemExit(f"{name}: targets differ from {names[0]} (max |diff| {max_diff:.2e})")
    preds = {name: runs[name]["preds"][genes].to_numpy() for name in names}
    n = len(fold_of)
    n_folds = len(np.unique(fold_of))

    # ── per-model summary ──────────────────────────────────────────────────────
    rows, per_gene_cols = [], {}
    for name in names:
        r = pooled_gene_r(preds[name], targets, fold_of)
        m = compute_metrics(preds[name], targets)
        pg = runs[name]["per_gene"].loc[genes]
        sig = pg["significant"].to_numpy(bool)
        fold_mean_r = runs[name]["cv_per_gene"].loc[genes, "pearson_r_mean"].to_numpy()
        rows.append({
            "model": name, "n_patients": n, "n_genes": len(genes),
            "pooled_mean_r": r.mean(), "pooled_median_r": np.median(r),
            "pooled_mean_spearman": np.nanmean(m["per_gene_spearman"]),
            "pooled_mean_r2": np.nanmean(m["per_gene_r2"]),
            "frac_r_pos": (r > 0).mean(), "frac_r_gt_05": (r > 0.5).mean(),
            "fold_mean_r": np.nanmean(fold_mean_r), "fold_median_r": np.nanmedian(fold_mean_r),
            "n_significant": int(sig.sum()), "frac_significant": sig.mean(),
            # the permutation test is not a t-test: heavy-tailed genes can pass at low r,
            # so give both edges of the boundary instead of a single R_sign
            "min_r_significant": float(r[sig].min()) if sig.any() else np.nan,
            "max_r_not_significant": float(r[~sig].max()) if (~sig).any() else np.nan,
            "n_r_gt_he2rna_lung_r_sign": int((r > HE2RNA_LUNG_R_SIGN).sum()),
            "n_fold_mean_r_gt_he2rna_lung_r_sign": int((fold_mean_r > HE2RNA_LUNG_R_SIGN).sum()),
        })
        per_gene_cols[f"{name}_r"] = r
        per_gene_cols[f"{name}_fold_mean_r"] = fold_mean_r
        per_gene_cols[f"{name}_significant"] = sig
    summary = pd.DataFrame(rows)

    # ── pairwise paired bootstrap ──────────────────────────────────────────────
    rng = np.random.default_rng(args.seed)
    boot_means = {name: np.empty(args.n_bootstrap) for name in names}
    for b, idx in enumerate(within_fold_bootstrap(fold_of, args.n_bootstrap, rng)):
        for name in names:
            boot_means[name][b] = pooled_gene_r(preds[name][idx], targets[idx], fold_of[idx]).mean()
    pair_rows = []
    for earlier, later in itertools.combinations(names, 2):  # later run minus earlier run
        r_later, r_earlier = per_gene_cols[f"{later}_r"], per_gene_cols[f"{earlier}_r"]
        lo, hi = np.percentile(boot_means[later] - boot_means[earlier], [2.5, 97.5])
        pair_rows.append({
            "comparison": f"{later} - {earlier}",
            "delta_mean_r": r_later.mean() - r_earlier.mean(), "ci_low": lo, "ci_high": hi,
            "frac_genes_improved": (r_later > r_earlier).mean(),
            "n_significant_in_both": int((per_gene_cols[f"{later}_significant"]
                                          & per_gene_cols[f"{earlier}_significant"]).sum()),
        })
    pairwise = pd.DataFrame(pair_rows)

    # ── significance thresholds (approximate, t-distribution) ─────────────────
    thresholds = pd.DataFrame([
        {"setting": f"ours: n={n}, {len(genes)} genes", "r_threshold":
         sidak_r_threshold(n, len(genes), df_lost=n_folds + 1)},
        {"setting": f"ours n={n}, 30,839 genes (HE2RNA gene count)", "r_threshold":
         sidak_r_threshold(n, 30839, df_lost=n_folds + 1)},
        {"setting": "HE2RNA lung: n=1,046, 30,839 genes", "r_threshold":
         sidak_r_threshold(1046, 30839, df_lost=2)},
    ])

    out = Path(args.out or f"outputs/comparison_{int(time.time())}")
    out.mkdir(parents=True, exist_ok=True)
    summary.to_csv(out / "summary.csv", index=False, float_format="%.4f")
    pairwise.to_csv(out / "pairwise.csv", index=False, float_format="%.4f")
    thresholds.to_csv(out / "thresholds.csv", index=False, float_format="%.4f")
    pd.DataFrame(per_gene_cols, index=pd.Index(genes, name="gene")).to_csv(
        out / "per_gene.csv", float_format="%.5f")

    with pd.option_context("display.width", 200, "display.max_columns", 50,
                           "display.float_format", "{:.4f}".format):
        text = "\n\n".join([
            f"Runs: " + ", ".join(f"{name}={item.split('=', 1)[1]}" for name, item in zip(names, args.run)),
            f"Pooled out-of-fold, {n} patients, {len(genes)} shared genes, within-fold centred",
            summary.set_index("model").T.to_string(),
            f"Paired within-fold patient bootstrap ({args.n_bootstrap} resamples)",
            pairwise.to_string(index=False),
            "Smallest r passing the first Holm–Šidák step (one-sided t approximation, α 0.05)",
            thresholds.to_string(index=False),
        ])
    (out / "report.txt").write_text(text + "\n")
    print(text)
    print(f"\n→ {out}")


if __name__ == "__main__":
    main()
