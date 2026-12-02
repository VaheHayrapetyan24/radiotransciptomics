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
"""

from __future__ import annotations

import argparse
import re
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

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


def residual_gain(run: str) -> dict:
    text = (OUT / run / "residual_gain.txt").read_text()
    m = re.search(r"gain\s*:\s*([+-][\d.]+) \(95% CI ([+-][\d.]+) to ([+-][\d.]+)", text)
    imp = re.search(r"genes improved\s*:\s*([\d.]+)%", text)
    full = re.search(r"offset \+ network\s*:\s*([\d.]+)", text)
    return {"gain": float(m[1]), "lo": float(m[2]), "hi": float(m[3]),
            "improved": float(imp[1]), "r": float(full[1])}


def n_significant(run_dir: Path) -> int:
    m = re.search(r"n_significant_genes\s*:\s*(\d+)", (run_dir / "cv_metrics.txt").read_text())
    return int(m[1])


def baseline_row(folder: str, model: str) -> dict:
    df = pd.read_csv(OUT / folder / "comparison.csv").set_index("model")
    row = df.loc[model]
    assert int(row["n_genes"]) == 1765, f"{folder}/{model}: {row['n_genes']} genes"
    return {"r": row["pooled_mean_gene_r"], "median": row["pooled_median_gene_r"],
            "sig": int(row["n_significant"])}


def fmt_gain(g: dict) -> str:
    return f"{g['gain']:+.3f} [{g['lo']:+.3f}, {g['hi']:+.3f}]"


def to_latex(df: pd.DataFrame, path: Path, colfmt: str) -> None:
    path.write_text(df.to_latex(index=False, escape=False, column_format=colfmt))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--log", default="sweep_configs/ablation/run_all.log")
    parser.add_argument("--out", default="outputs/comparison_ablation")
    args = parser.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    new = parse_log(Path(args.log))

    # Table 1: k sweep
    rows = []
    for k in (5, 10, 15, 20, 30, 40, 50):
        folder = new[f"k={k}"]
        t, g = baseline_row(folder, "tcga_pca"), baseline_row(folder, "gse_pca")
        rows.append({"$k$": k, "TCGA mean $r$": t["r"], "TCGA median $r$": t["median"],
                     "TCGA sig.": t["sig"], "GSE-train mean $r$": g["r"], "GSE-train sig.": g["sig"]})
    k_df = pd.DataFrame(rows)
    ref = k_df.loc[k_df["$k$"] == 20, "TCGA mean $r$"].item()
    k_df.insert(2, "$\\Delta$ vs $k{=}20$", k_df["TCGA mean $r$"] - ref)
    k_df.to_csv(out / "baseline_k.csv", index=False)
    to_latex(k_df.round(4), out / "baseline_k.tex", "@{}rcccccc@{}")

    # Table 2: inputs × model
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
    rows, plot_rows = [], []
    for step, change, real, shuf in LADDER:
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
        real, shuf = new[f"mixer_{key}"], new[f"mixer_{key}_shuf"]
        g, s = residual_gain(real), residual_gain(shuf)
        rows.append({"Mixer": label, "Mean $r$": f"{g['r']:.3f}", "Sig.": n_significant(OUT / real),
                     "Gain, real CT": fmt_gain(g), "Gain, shuffled CT": fmt_gain(s),
                     "Genes improved": f"{g['improved']:.1f}\\%"})
        mix_plot.append((key, g, s))
    mix_df = pd.DataFrame(rows)
    mix_df.to_csv(out / "mixer.csv", index=False)
    to_latex(mix_df, out / "mixer.tex", "@{}lccccc@{}")

    plot_gains(plot_rows, out / "ablation_gain.pdf")
    for name in ("baseline_k", "baseline_inputs", "ladder", "mixer"):
        print(f"\n== {name}\n" + pd.read_csv(out / f"{name}.csv").to_string(index=False))
    print(f"\n→ {out}")


def plot_gains(rows: list, path: Path) -> None:
    """Gain over the clinical offset with 95% CI per ladder step, real vs shuffled CT."""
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
    ax.set_xlabel("Gain in mean per-gene $r$ over the clinical baseline (95% CI)")
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False, loc="lower left", fontsize=8)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


if __name__ == "__main__":
    main()
