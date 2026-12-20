"""
Ablation tables for the paper (reviewer comment on §4.1 and §4.3). No training: reads
finished run folders.

  Table 1  baseline k sweep        clinical inputs, TCGA vs GSE-train axes, k ∈ {5..50}
  Table 2  baseline inputs         ridge / tcga_pca / gse_pca × clinical / imaging / tokenizer / all
  Table 3  design ladder           residual model steps s0 → s4, gain over the clinical offset,
                                   real CT vs shuffled CT
  Table 4  mixer                   attention vs mean pooling vs MLP (same low-rank FMCIB model)

The new runs come from sweep_configs/ablation/run_all.sh, whose log maps each step to its
output folder.

    uv run python -m scripts.ablation_tables
Writes outputs/comparison_ablation/{*.csv, *.tex, ablation_gain.pdf}.

--preset preop: the same tables with the tissue-derived groups (clinical_pathology,
clinical_genomics) off. The offset/baseline is gse_pca on demographics + semantic CT, the
k sweep is relative to GSE-train axes at k = 20, and a fifth table compares offset choices.
Runs from sweep_configs/ablation_preop/run_all.sh plus the final low-rank model.

    uv run python -m scripts.ablation_tables --preset preop
Writes outputs/comparison_ablation_preop/.
"""

from __future__ import annotations

import argparse
import re
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from utils.evaluation.cross_validation import pooled_gene_r, within_fold_bootstrap

OUT = Path("outputs")

# Existing baseline runs, 1,765 genes (scripts/baseline.py, k = 20).
BASELINE_INPUTS = {
    "Clinical": "baseline_clinical_1794489420",
    "Clinical + semantic + radiomic": "baseline_tokenizer_1794489448",
    "All features": "baseline_all_1794489066",
}

# Design ladder (sweep_configs/ladder): (step, change, real run, shuffled run).
LADDER = [
    ("s0", "Transformer + gene decoder on the residual (alignment loss on)", "run_1794491036", "run_1794491948"),
    ("s1a", "Alignment loss off", "run_1794503218", "run_1794504146"),
    ("s1b", "+ learned residual gate", "run_1794505058", "run_1794505948"),
    ("s2", "Gene decoder $\\rightarrow$ low-rank head (from s1a)", "run_1794506843", "run_1794507142"),
    ("s3", "Smaller model ($d$ 256$\\rightarrow$64)$^\\dagger$", "run_1794507446", "run_1794507771"),
    ("s4", "$64^3$ CNN patch $\\rightarrow$ FMCIB (final)", "run_1794508104", "run_1794508270"),
]

MIXERS = [("transformer", "Attention (1 encoder layer, final)"),
          ("none", "Mean pooling (no attention)"),
          ("mlp", "MLP on concatenated features")]

# ── preset preop: tissue-derived groups off ───────────────────────────────────
PREOP_FINAL = ("run_1797076356", "run_1797076499")  # final low-rank FMCIB model / shuffled

# baseline runs (scripts/baseline.py, k = 20) by input groups
PREOP_BASELINE_INPUTS = {
    "Demographics": "baseline_demographics_1797075635",
    "Semantic CT": "baseline_tokenizer-no_clinical_pathology-no_clinical_genomics-no_radiomics_firstorder"
                   "-no_radiomics_glcm-no_radiomics_glrlm-no_radiomics_glszm-no_radiomics_ngtdm"
                   "-no_radiomics_shape-no_clinical_demographics_1797075570",
    "PyRadiomics": "baseline_tokenizer-no_clinical_pathology-no_clinical_genomics-no_nodule_location"
                   "-no_nodule_morphology-no_associated_findings-no_internal_emphysema"
                   "-no_clinical_demographics_1797075588",
    "Demographics + semantic CT": "baseline_preop_demo_semantic_1797081580",
    "Demographics + PyRadiomics": "baseline_tokenizer-no_clinical_pathology-no_clinical_genomics"
                                  "-no_nodule_location-no_nodule_morphology-no_associated_findings"
                                  "-no_internal_emphysema_1797075598",
    "Semantic CT + PyRadiomics": "baseline_tokenizer-no_clinical_pathology-no_clinical_genomics"
                                 "-no_clinical_demographics_1797075609",
    "Demographics + semantic CT + PyRadiomics":
        "baseline_tokenizer-no_clinical_pathology-no_clinical_genomics_1797075201",
}

# ladder: (step, change, log label); s4 is the final model
PREOP_LADDER = [
    ("s0", "Transformer + gene decoder on the residual (alignment loss on)", "s0_align_on"),
    ("s1a", "Alignment loss off", "s1a_align_off"),
    ("s1b", "+ learned residual gate", "s1b_gate"),
    ("s2", "Gene decoder $\\rightarrow$ low-rank head (from s1a)", "s2_lowrank"),
    ("s3", "Smaller model ($d$ 256$\\rightarrow$64)$^\\dagger$", "s3_lowrank_small"),
    ("s4", "$64^3$ CNN patch $\\rightarrow$ FMCIB (final)", None),
]

# offset choice (sweep_configs/preop): (offset inputs, axes, real run, shuffled run)
PREOP_OFFSETS = [
    ("Demographics (network: semantic CT + PyRadiomics + FMCIB)", "TCGA", "run_1797071446", "run_1797071599"),
    ("Demographics + semantic CT (network: PyRadiomics + FMCIB)", "TCGA", "run_1797075869", "run_1797076012"),
    ("Demographics + semantic CT (network: PyRadiomics + FMCIB), final", "GSE-train", *PREOP_FINAL),
]

PRESETS = {
    "original": {"log": "sweep_configs/ablation/run_all.log", "out": "outputs/comparison_ablation"},
    "preop": {"log": "sweep_configs/ablation_preop/run_all.log", "out": "outputs/comparison_ablation_preop"},
}


def parse_log(path: Path) -> dict[str, str]:
    """'### label' followed by a line ending in the output folder → {label: folder name}."""
    runs, label = {}, None
    for line in path.read_text().splitlines():
        if line.startswith("### "):
            label = line[4:].strip()
        elif label and ("outputs/" in line):
            runs[label] = Path(line.split("→")[-1].strip()).name
            label = None
    return runs


def residual_gain(run: str, seed: int = 42, n_boot: int = 2000) -> dict:
    """
    Gain of offset + network over the offset alone, recomputed at full precision from the
    saved predictions as in utils.residual.residual_gain (residual_gain.txt has only 4
    decimals, and rounding those to 3 again gives wrong last digits). The offsets are saved
    in scaled units; each fold's per-gene affine map back to expression scale is taken from
    its targets. The result is checked against residual_gain.txt.
    """
    run_dir = OUT / run
    pool = pd.read_csv(run_dir / "pooled" / "pooled_test_predictions.csv")
    genes = [c[5:] for c in pool.columns if c.startswith("Pred ")]
    fold_of = pool["fold"].to_numpy()
    preds = pool[[f"Pred {g}" for g in genes]].to_numpy()
    targets = pool[[f"Target {g}" for g in genes]].to_numpy()
    offsets = np.zeros_like(preds)
    for fold in np.unique(fold_of):
        rows = np.flatnonzero(fold_of == fold)
        scaled = pd.read_csv(run_dir / f"fold_{fold}" / "test_predictions.csv")
        off = pd.read_csv(run_dir / f"fold_{fold}" / "offset_predictions.csv")
        assert list(pool["sample_id"].iloc[rows]) == list(scaled["sample_id"]) == list(off["sample_id"])
        t_scaled = scaled[[f"Target {g}" for g in genes]].to_numpy()
        scale = targets[rows].std(0) / np.maximum(t_scaled.std(0), 1e-12)
        # centring within folds removes the shift, so only the scale is needed
        offsets[rows] = off[[f"Offset {g}" for g in genes]].to_numpy() * scale

    r_full, r_offset = pooled_gene_r(preds, targets, fold_of), pooled_gene_r(offsets, targets, fold_of)
    rng = np.random.default_rng(seed)
    boot = np.array([pooled_gene_r(preds[i], targets[i], fold_of[i]).mean()
                     - pooled_gene_r(offsets[i], targets[i], fold_of[i]).mean()
                     for i in within_fold_bootstrap(fold_of, n_boot, rng)])
    lo, hi = np.percentile(boot, [2.5, 97.5])
    g = {"gain": float(r_full.mean() - r_offset.mean()), "lo": float(lo), "hi": float(hi),
         "improved": float((r_full > r_offset).mean() * 100), "r": float(r_full.mean()),
         "offset": float(r_offset.mean())}

    text = (run_dir / "residual_gain.txt").read_text()
    m = re.search(r"gain\s*:\s*([+-][\d.]+) \(95% CI ([+-][\d.]+) to ([+-][\d.]+)", text)
    saved = {"gain": float(m[1]), "lo": float(m[2]), "hi": float(m[3]),
             "r": float(re.search(r"offset \+ network\s*:\s*([\d.]+)", text)[1]),
             "offset": float(re.search(r"offset alone\s*:\s*([\d.]+)", text)[1])}
    for key, value in saved.items():
        assert abs(g[key] - value) <= 6e-5, f"{run}: {key} {g[key]:.6f} vs residual_gain.txt {value}"
    return g


def n_significant(run_dir: Path) -> int:
    m = re.search(r"n_significant_genes\s*:\s*(\d+)", (run_dir / "cv_metrics.txt").read_text())
    return int(m[1])


def baseline_row(folder: str, model: str) -> dict:
    df = pd.read_csv(OUT / folder / "comparison.csv").set_index("model")
    row = df.loc[model]
    assert int(row["n_genes"]) == 1765, f"{folder}/{model}: {row['n_genes']} genes"
    # comparison.csv has 4 decimals; take the means from the per-gene file at full precision
    r = pd.read_csv(OUT / folder / model / "pooled" / "pooled_per_gene.csv")["pearson_r"]
    assert len(r) == 1765 and abs(r.mean() - row["pooled_mean_gene_r"]) <= 6e-5, f"{folder}/{model}"
    return {"r": float(r.mean()), "median": float(r.median()), "sig": int(row["n_significant"])}


def fmt_gain(g: dict) -> str:
    return f"{g['gain']:+.3f} [{g['lo']:+.3f}, {g['hi']:+.3f}]"


def to_latex(df: pd.DataFrame, path: Path, colfmt: str) -> None:
    path.write_text(df.to_latex(index=False, escape=False, column_format=colfmt))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--preset", default="original", choices=PRESETS,
                        help="original: clinical offset (old paper); preop: tissue-derived groups off")
    parser.add_argument("--log", default=None, help="run_all.log (default: the preset's)")
    parser.add_argument("--out", default=None, help="output folder (default: the preset's)")
    args = parser.parse_args()
    preop = args.preset == "preop"
    out = Path(args.out or PRESETS[args.preset]["out"])
    out.mkdir(parents=True, exist_ok=True)
    new = parse_log(Path(args.log or PRESETS[args.preset]["log"]))
    names = ["baseline_k", "baseline_inputs", "ladder", "mixer"]

    # Table 1: k sweep (Δ against the baseline's own axes at k = 20: TCGA, or GSE-train for preop)
    rows = []
    for k in (5, 10, 15, 20, 30, 40, 50):
        folder = new[f"k={k}"]
        t, g = baseline_row(folder, "tcga_pca"), baseline_row(folder, "gse_pca")
        tcga = {"TCGA mean $r$": t["r"], "TCGA median $r$": t["median"], "TCGA sig.": t["sig"]}
        gse = {"GSE-train mean $r$": g["r"], "GSE-train median $r$": g["median"], "GSE-train sig.": g["sig"]}
        if preop:
            rows.append({"$k$": k, **gse, **tcga})
        else:
            gse.pop("GSE-train median $r$")
            rows.append({"$k$": k, **tcga, **gse})
    k_df = pd.DataFrame(rows)
    ref_col = "GSE-train mean $r$" if preop else "TCGA mean $r$"
    ref = k_df.loc[k_df["$k$"] == 20, ref_col].item()
    k_df.insert(2, "$\\Delta$ vs $k{=}20$", k_df[ref_col] - ref)
    k_df.to_csv(out / "baseline_k.csv", index=False)
    to_latex(k_df.round(4), out / "baseline_k.tex", "@{}r" + "c" * (k_df.shape[1] - 1) + "@{}")

    # Table 2: inputs × model
    if preop:
        inputs = dict(PREOP_BASELINE_INPUTS)
    else:
        inputs = dict(BASELINE_INPUTS)
        inputs["Semantic + radiomic"] = new["imaging"]
    rows = []
    for name, folder in inputs.items():
        row = {"Inputs": name}
        for model, label in (("ridge", "Ridge"), ("tcga_pca", "TCGA axes"), ("gse_pca", "GSE-train axes")):
            b = baseline_row(folder, model)
            row[label] = f"{b['r']:.3f} ({b['sig']})"
        rows.append(row)
    in_df = pd.DataFrame(rows)
    in_df.to_csv(out / "baseline_inputs.csv", index=False)
    to_latex(in_df, out / "baseline_inputs.tex", "@{}lccc@{}")

    # Table 3: ladder
    if preop:
        ladder = [(step, change, *((new[label], new[f"{label}_shuffled"]) if label else PREOP_FINAL))
                  for step, change, label in PREOP_LADDER]
    else:
        ladder = LADDER
    rows, plot_rows = [], []
    for step, change, real, shuf in ladder:
        g, s = residual_gain(real), residual_gain(shuf)
        rows.append({"Step": step, "Change": change, "Mean $r$": f"{g['r']:.3f}",
                     "Sig.": n_significant(OUT / real), "Gain, real CT": fmt_gain(g),
                     "Gain, shuffled CT": fmt_gain(s), "Real $-$ shuffled": f"{g['gain'] - s['gain']:+.3f}"})
        plot_rows.append((step, g, s))
    lad_df = pd.DataFrame(rows)
    lad_df.to_csv(out / "ladder.csv", index=False)
    to_latex(lad_df, out / "ladder.tex", "@{}l>{\\raggedright\\arraybackslash}p{0.3\\textwidth}ccccc@{}")

    # Table 4: mixer
    rows, mix_plot = [], []
    for key, label in MIXERS:
        if preop:
            real, shuf = PREOP_FINAL if key == "transformer" else (new[f"mixer_{key}"],
                                                                   new[f"mixer_{key}_shuffled"])
        else:
            real, shuf = new[f"mixer_{key}"], new[f"mixer_{key}_shuf"]
        g, s = residual_gain(real), residual_gain(shuf)
        rows.append({"Mixer": label, "Mean $r$": f"{g['r']:.3f}", "Sig.": n_significant(OUT / real),
                     "Gain, real CT": fmt_gain(g), "Gain, shuffled CT": fmt_gain(s),
                     "Genes improved": f"{g['improved']:.1f}\\%"})
        mix_plot.append((key, g, s))
    mix_df = pd.DataFrame(rows)
    mix_df.to_csv(out / "mixer.csv", index=False)
    to_latex(mix_df, out / "mixer.tex", "@{}lccccc@{}")

    # Table 5 (preop): offset choice; each gain is over its own offset
    if preop:
        rows = []
        for offset, axes, real, shuf in PREOP_OFFSETS:
            g, s = residual_gain(real), residual_gain(shuf)
            rows.append({"Offset inputs": offset, "Axes": axes, "Offset $r$": f"{g['offset']:.3f}",
                         "Mean $r$": f"{g['r']:.3f}", "Sig.": n_significant(OUT / real),
                         "Gain, real CT": fmt_gain(g), "Gain, shuffled CT": fmt_gain(s)})
        off_df = pd.DataFrame(rows)
        off_df.to_csv(out / "offset.csv", index=False)
        to_latex(off_df, out / "offset.tex", "@{}>{\\raggedright\\arraybackslash}p{0.3\\textwidth}cccccc@{}")
        names.append("offset")

    plot_gains(plot_rows, out / "ablation_gain.pdf",
               "baseline offset" if preop else "clinical baseline")
    for name in names:
        print(f"\n== {name}\n" + pd.read_csv(out / f"{name}.csv").to_string(index=False))
    print(f"\n→ {out}")


def plot_gains(rows: list, path: Path, reference: str = "clinical baseline") -> None:
    """Gain over the offset with 95% CI per ladder step, real vs shuffled CT."""
    fig, ax = plt.subplots(figsize=(6.0, 3.0))
    y = range(len(rows))
    for offset, idx, color, label in ((-0.12, 1, "#2a6fdb", "Real CT"), (0.12, 2, "#9a9a9a", "Shuffled CT")):
        for i, row in enumerate(rows):
            g = row[idx]
            ax.errorbar(g["gain"], i + offset, xerr=[[g["gain"] - g["lo"]], [g["hi"] - g["gain"]]],
                        fmt="o", color=color, ms=4, capsize=2, lw=1.2,
                        label=label if i == 0 else None)
    ax.axvline(0, color="black", lw=0.8)
    ax.set_yticks(list(y), [r[0] for r in rows])
    ax.invert_yaxis()
    ax.set_xlabel(f"Gain in mean per-gene $r$ over the {reference} (95% CI)")
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False, loc="lower left", fontsize=8)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


if __name__ == "__main__":
    main()
