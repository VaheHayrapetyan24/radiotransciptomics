"""Build Supplementary File 2 of the journal paper: per-gene results of the three models.

Reads the pooled out-of-fold per-gene results of the three pre-operative models (1,765 genes
selected in all five folds, n = 117) and writes paper/supplementary/Supplementary_File_2.xlsx.

Usage: uv run python -m scripts.supplementary_per_gene_xlsx
"""

from pathlib import Path

import pandas as pd
from openpyxl import Workbook
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
from openpyxl.utils import get_column_letter

ROOT = Path(__file__).resolve().parents[1]
RUNS = {  # same runs as outputs/comparison_preop/two_stage_vs_semantic_offset/report.txt
    "Low-rank baseline": "outputs/baseline_preop_demo_semantic_1797081580/gse_pca/cv_per_gene.csv",
    "Low-rank residual FMCIB": "outputs/run_1797076356/cv_per_gene.csv",
    "Transformer + gene decoder": "outputs/run_1797079795/cv_per_gene.csv",
}
COMPARISON = "outputs/comparison_preop/two_stage_vs_semantic_offset/per_gene.csv"
OUT = ROOT / "paper/supplementary/Supplementary_File_2.xlsx"

STATS = [  # (column in cv_per_gene.csv, header, number format)
    ("pooled_pearson_r", "Pooled r", "0.000"),
    ("pearson_r_mean", "Fold-mean r", "0.000"),
    ("pooled_p_value", "p", "0.00E+00"),
    ("pooled_p_corrected", "Adjusted p", "0.00E+00"),
    ("pooled_significant", "Significant", "General"),
]

FONT = "Arial"
HEAD_FILL = PatternFill("solid", fgColor="D9E1F2")
THIN = Side(style="thin", color="808080")


def load() -> pd.DataFrame:
    genes = pd.read_csv(ROOT / COMPARISON)["gene"]
    parts = []
    for model, path in RUNS.items():
        d = pd.read_csv(ROOT / path).set_index("gene")
        d = d[d["n_folds"] == 5].loc[genes, [c for c, _, _ in STATS]]
        d.columns = pd.MultiIndex.from_product([[model], [h for _, h, _ in STATS]])
        parts.append(d)
    table = pd.concat(parts, axis=1)
    assert len(table) == 1765 and table.notna().all().all()
    return table.sort_values(("Low-rank residual FMCIB", "Pooled r"), ascending=False)


def write_sheet(ws, table: pd.DataFrame, title: str) -> None:
    models = list(RUNS)
    ncol = 1 + len(models) * len(STATS) + 2
    ws["A1"] = title
    ws["A1"].font = Font(name=FONT, bold=True, size=12)
    # header rows 3 (model) and 4 (statistic)
    ws.cell(3, 1, "Gene")
    ws.merge_cells(start_row=3, start_column=1, end_row=4, end_column=1)
    col = 2
    for m in models:
        ws.cell(3, col, m)
        ws.merge_cells(start_row=3, start_column=col, end_row=3, end_column=col + len(STATS) - 1)
        for i, (_, h, _) in enumerate(STATS):
            ws.cell(4, col + i, h)
        col += len(STATS)
    gain_col, all_col = col, col + 1
    ws.cell(3, gain_col, "FMCIB − baseline")
    ws.cell(4, gain_col, "Δ pooled r")
    ws.cell(3, all_col, "All three models")
    ws.cell(4, all_col, "Significant")
    for r in (3, 4):
        for c in range(1, ncol + 1):
            cell = ws.cell(r, c)
            cell.font = Font(name=FONT, bold=True)
            cell.fill = HEAD_FILL
            cell.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)
            cell.border = Border(bottom=THIN) if r == 4 else Border()

    letter = {(m, h): get_column_letter(2 + i * len(STATS) + j)
              for i, m in enumerate(models) for j, (_, h, _) in enumerate(STATS)}
    for k, (gene, row) in enumerate(table.iterrows()):
        r = 5 + k
        ws.cell(r, 1, gene).font = Font(name=FONT, italic=True)
        c = 2
        for m in models:
            for _, h, fmt in STATS:
                v = row[(m, h)]
                cell = ws.cell(r, c, bool(v) if h == "Significant" else float(v))
                cell.number_format = fmt
                cell.font = Font(name=FONT)
                c += 1
        b, f = letter[("Low-rank baseline", "Pooled r")], letter[("Low-rank residual FMCIB", "Pooled r")]
        g = ws.cell(r, gain_col, f"={f}{r}-{b}{r}")
        g.number_format = "+0.000;-0.000;0.000"
        g.font = Font(name=FONT)
        sig = [letter[(m, "Significant")] for m in models]
        a = ws.cell(r, all_col, "=AND(" + ",".join(f"{s}{r}" for s in sig) + ")")
        a.font = Font(name=FONT)

    ws.column_dimensions["A"].width = 14
    for c in range(2, ncol + 1):
        ws.column_dimensions[get_column_letter(c)].width = 11.5
    ws.row_dimensions[3].height = 30
    ws.freeze_panes = "B5"
    ws.auto_filter.ref = f"A4:{get_column_letter(ncol)}{4 + len(table)}"


README = [
    ("Supplementary File 2. Per-gene results of the three models", True),
    ("", False),
    ("Cross-Modality Radiotranscriptomic Translation via Transformer Architectures", False),
    ("", False),
    ("Contents", True),
    ("All genes: the 1,765 highly variable genes selected in all five cross-validation folds, sorted by the "
     "pooled r of the low-rank residual model with FMCIB.", False),
    ("Shared genes (73): the genes that are significant in all three models (Supplementary Fig. S5), "
     "sorted by their mean pooled r over the three models.", False),
    ("", False),
    ("Columns (one block per model)", True),
    ("Pooled r: Pearson correlation between measured and predicted expression over all 117 patients, "
     "using pooled out-of-fold predictions centered within each fold.", False),
    ("Fold-mean r: Pearson correlation computed within each test fold (about 23 patients), averaged over "
     "the five folds.", False),
    ("p: one-sided permutation p-value, p = (1 + b) / (1 + M), with patients shuffled within folds "
     "(M = 400,000). A gene stopped being permuted once 20 permuted correlations reached its observed "
     "value, so large p-values are approximate.", False),
    ("Adjusted p: Holm–Šidák adjusted p-value across the 1,765 genes.", False),
    ("Significant: adjusted p < 0.05.", False),
    ("FMCIB − baseline, Δ pooled r: pooled r of the low-rank residual model minus that of the "
     "low-rank baseline (formula).", False),
    ("All three models, Significant: TRUE if the gene is significant in all three models (formula).", False),
    ("", False),
    ("Models", True),
    ("Low-rank baseline: demographics and semantic CT features onto the top 20 expression axes "
     "of the training patients.", False),
    ("Low-rank residual FMCIB: baseline prediction plus a correction from PyRadiomics features "
     "and 16 FMCIB components on the same 20 axes.", False),
    ("Transformer + gene decoder: transformer over feature-group tokens and a CT patch, with a "
     "TCGA-pretrained gene decoder.", False),
    ("", False),
    ("Data: GSE103584 (n = 117 patients). Expression is log10(x + 1) transformed and standardized per gene "
     "within each fold, on the training patients.", False),
]


def main() -> None:
    table = load()
    sig_cols = [(m, "Significant") for m in RUNS]
    shared = table[table[sig_cols].all(axis=1)].copy()
    assert len(shared) == 73
    mean_r = shared[[(m, "Pooled r") for m in RUNS]].mean(axis=1)
    shared = shared.loc[mean_r.sort_values(ascending=False).index]

    wb = Workbook()
    ws = wb.active
    ws.title = "README"
    for i, (text, bold) in enumerate(README, start=1):
        cell = ws.cell(i, 1, text)
        cell.font = Font(name=FONT, bold=bold, size=12 if i == 1 else 10)
        cell.alignment = Alignment(wrap_text=True, vertical="top")
    ws.column_dimensions["A"].width = 120

    write_sheet(wb.create_sheet("All genes"), table,
                "Per-gene results, 1,765 genes, n = 117, pooled out-of-fold")
    write_sheet(wb.create_sheet("Shared genes (73)"), shared,
                "Genes significant in all three models (Holm–Šidák, α = 0.05)")
    OUT.parent.mkdir(parents=True, exist_ok=True)
    wb.save(OUT)
    print(OUT)


if __name__ == "__main__":
    main()
