"""
Paired per-gene correlation scatter: each model's per-gene Pearson r against a reference
model (the clinical baseline), one panel per model, from a scripts.compare_models
per_gene.csv. No recomputation: it plots the pooled out-of-fold r and the Holm–Šidák
significance flags already in that file.

Each point is a gene. The dashed line is y = x, so points above it are genes the model
predicts better than the reference. Colour marks where the gene is significant:
grey = neither, the model's own colour = that model only, the reference colour =
reference only, dark = both. Each model keeps one colour in every panel.

    uv run python -m scripts.plot_gene_correlation \
        --per-gene outputs/comparison_encoder_v3/per_gene.csv \
        --reference baseline=Clinical \
        --model lowrank_fmcib=Low-rank --model transformer_v3=Transformer \
        --pair lowrank_fmcib,transformer_v3

With --heatmap it also draws the genes Holm-significant in every model (reference
included) as a heatmap of per-gene r, one column per model. Genes are sorted by mean r
and split into side-by-side blocks of --heatmap-rows genes so every name stays legible
(--heatmap-top keeps only the N best; --annotate prints r in each cell). --heatmap-page W,H
instead fills a W×H-inch page at print size for a full-page paper figure.

--combined W,H writes a 2×2 print-size paper figure: the three scatter panels (a–c) and a
heatmap of the --combined-top genes significant in every model, r printed in each cell (d).

Writes <out>.png and <out>.pdf (default: outputs/plots/gene_correlation/<csv folder name>),
plus <out>_heatmap.png/.pdf with --heatmap (<out>_heatmap_page.* with --heatmap-page,
<out>_combined.* with --combined, <out>_journal.* with --journal).
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap

# Fixed categorical order (reference first): colour follows the model, never its position.
COLOURS = ["#2a78d6", "#eb6834", "#1baf7a", "#6250d6", "#e87ba4"]
BOTH, NEITHER, INK, GRID = "#3b3a37", "#d6d5d0", "#52514e", "#9a9993"
# Sequential single-hue ramp (blue, light → dark) for magnitude of r.
R_CMAP = LinearSegmentedColormap.from_list(
    "r_blue", ["#cde2fb", "#9ec5f4", "#5598e7", "#2a78d6", "#1c5cab", "#104281", "#0d366b"])


def parse_named(item: str) -> tuple[str, str]:
    """'column=Label' → (column, Label); a bare 'column' is its own label."""
    name, _, label = item.partition("=")
    return name, label or name


def scatter_panel(ax, df, x, y, labels, colours, lim, fs=None, title=None, legend_outside=False,
                  legend_below=False):
    fs = fs or {"point": 7, "stats": 8, "legend": 7, "title": 10}
    rx, ry = df[f"{x}_r"], df[f"{y}_r"]
    sx, sy = df[f"{x}_significant"].astype(bool), df[f"{y}_significant"].astype(bool)
    groups = [
        ("neither", ~sx & ~sy, NEITHER),
        (f"{labels[x]} only", sx & ~sy, colours[x]),
        (f"{labels[y]} only", sy & ~sx, colours[y]),
        ("both", sx & sy, BOTH),
    ]
    for name, mask, colour in groups:
        ax.scatter(rx[mask], ry[mask], s=fs["point"], c=colour, lw=0, alpha=0.85,
                   label=f"{name} ({int(mask.sum())})", rasterized=True)
    ax.plot(lim, lim, color=INK, lw=1, ls="--", zorder=0)
    ax.axhline(0, color=GRID, lw=0.5, zorder=0)
    ax.axvline(0, color=GRID, lw=0.5, zorder=0)
    ax.set(xlim=lim, ylim=lim, aspect="equal",
           xlabel=f"{labels[x]}: per-gene $r$", ylabel=f"{labels[y]}: per-gene $r$")

    delta = ry - rx
    median_delta = f"{delta.median():+.3f}".replace("-", "\u2212")  # typographic minus
    stats = (f"median Δ$r$ {median_delta}\n"
             f"above diagonal {(delta > 0).mean():.0%}\n"
             f"$r$ between models {np.corrcoef(rx, ry)[0, 1]:.2f}")
    if legend_below:      # stats under the x label, legend under the stats: nothing covers points
        ax.text(-0.02, -0.26, stats, transform=ax.transAxes, va="top", ha="left",
                fontsize=fs["stats"], color=INK, linespacing=1.25)
    elif legend_outside:
        # beside the axes, above the legend: inside, it would hide the well-predicted genes
        # (top right of the diagonal) whenever they reach the top-left corner
        ax.text(1.02, 1.0, stats, transform=ax.transAxes, va="top", ha="left",
                fontsize=fs["stats"], color=INK)
    else:
        ax.text(0.03, 0.97, stats, transform=ax.transAxes, va="top", fontsize=fs["stats"], color=INK,
                bbox={"facecolor": "white", "edgecolor": "none", "pad": 1.5}, zorder=5)
    # outside: to the right of the axes, bottom-aligned (compact figures where it would cover points)
    if legend_below:      # under the x label, left-aligned with the axes
        where = {"loc": "upper left", "bbox_to_anchor": (-0.035, -0.5)}
    elif legend_outside:
        where = {"loc": "lower left", "bbox_to_anchor": (1.02, 0)}
    else:
        where = {"loc": "lower right"}
    ax.legend(title="Holm\u2013\u0160id\u00e1k significant in", frameon=False, **where, alignment="left",
              fontsize=fs["legend"], title_fontsize=fs["legend"], handletextpad=0.2, markerscale=1.5,
              borderaxespad=0.2, labelspacing=0.25)
    ax.set_title(title or f"{labels[y]} vs {labels[x]}", loc="left", fontsize=fs["title"], color="#0b0b0b")


def shared_genes(df, names, top):
    """Genes significant in every model, sorted by mean r; returns (table, n before --top)."""
    shared = np.logical_and.reduce([df[f"{n}_significant"].astype(bool) for n in names])
    sub = df.loc[shared, ["gene"] + [f"{n}_r" for n in names]].copy()
    sub["mean_r"] = sub[[f"{n}_r" for n in names]].mean(axis=1)
    sub = sub.sort_values("mean_r", ascending=False)
    return (sub.head(top) if top else sub), len(sub)


def draw_block(ax, block, names, labels, rows, vmin, vmax, annotate, fs_gene, fs_model, rotation):
    vals = block[[f"{m}_r" for m in names]].to_numpy()
    im = ax.imshow(vals, cmap=R_CMAP, vmin=vmin, vmax=vmax, aspect="auto", interpolation="nearest")
    # white gap between cells
    ax.set_xticks(np.arange(len(names) + 1) - 0.5, minor=True)
    ax.set_yticks(np.arange(len(block) + 1) - 0.5, minor=True)
    ax.grid(which="minor", color="white", lw=0.6)
    ax.tick_params(which="minor", length=0)
    ax.xaxis.tick_top()
    ax.set_xticks(range(len(names)), [labels[m] for m in names], rotation=rotation,
                  ha="center" if rotation == 90 else "left", fontsize=fs_model)
    ax.set_yticks(range(len(block)), block["gene"], fontsize=fs_gene, fontstyle="italic")
    ax.tick_params(axis="both", length=0, pad=1.5)
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.set_ylim(rows - 0.5, -0.5)  # same row height in every block
    if annotate:
        mid = (vmin + vmax) / 2
        for i, row in enumerate(vals):
            for j, v in enumerate(row):
                ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=fs_gene - 1,
                        color="white" if v > mid else "#0b0b0b")
    return im


def heatmap(df, labels, out, rows_per_block, top, annotate):
    """Per-gene r of the genes significant in every model, split into side-by-side blocks."""
    names = list(labels)
    sub, n_shared = shared_genes(df, names, top)
    n = len(sub)
    if n == 0:
        print("No gene is significant in every model: heatmap skipped")
        return
    values = sub[[f"{m}_r" for m in names]].to_numpy()
    vmin, vmax = np.floor(values.min() * 20) / 20, np.ceil(values.max() * 20) / 20

    n_blocks = int(np.ceil(n / rows_per_block))
    rows = int(np.ceil(n / n_blocks))  # balance the blocks
    cell_h, cell_w = 0.14, 0.42 if annotate else 0.3
    block_w, label_w = len(names) * cell_w, 0.95  # inches; label_w leaves room for gene names
    fig_w = n_blocks * (block_w + label_w) + 0.9
    fig_h = rows * cell_h + 1.3
    fig, axes = plt.subplots(1, n_blocks, figsize=(fig_w, fig_h), squeeze=False,
                             gridspec_kw={"wspace": label_w / block_w})
    for b, ax in enumerate(axes[0]):
        im = draw_block(ax, sub.iloc[b * rows:(b + 1) * rows], names, labels, rows,
                        vmin, vmax, annotate, 6, 7, 45)
    cbar = fig.colorbar(im, ax=axes[0].tolist(), shrink=min(1.0, 4 / fig_h), aspect=25, pad=0.02)
    cbar.set_label("Per-gene Pearson r (pooled out-of-fold)", color=INK)
    cbar.outline.set_visible(False)
    what = f"Top {n} of {n_shared}" if n < n_shared else f"{n}"
    # above the rotated model names (≈0.8 in tall), which sit on top of the axes
    fig.suptitle(f"{what} genes Holm-significant in all {len(names)} models, sorted by mean r",
                 x=0.01, y=axes[0][0].get_position().y1 + 0.85 / fig_h, ha="left", va="bottom", fontsize=10)

    path = out.with_name(out.name + "_heatmap")
    for ext in ("png", "pdf"):
        fig.savefig(path.with_suffix(f".{ext}"), dpi=200, bbox_inches="tight")
    sub.drop(columns="mean_r").to_csv(path.with_suffix(".csv"), index=False)
    print(f"→ {path}.png / .pdf / .csv  ({n} genes, {n_blocks} blocks)")


def heatmap_page(df, labels, out, page_w, page_h, top, annotate, fs_gene=6.0, fs_model=6.5):
    """
    Same heatmap laid out to fill a page of exactly page_w × page_h inches (the LaTeX text
    block minus the caption), at final print size: include it with width=\\textwidth and
    no font is rescaled. The number of blocks is the fewest that keeps rows ≥ 1.4× the
    gene font; no title (the caption carries it), horizontal colour bar at the bottom.
    """
    names = list(labels)
    sub, _ = shared_genes(df, names, top)
    n = len(sub)
    if n == 0:
        print("No gene is significant in every model: heatmap skipped")
        return
    values = sub[[f"{m}_r" for m in names]].to_numpy()
    vmin, vmax = np.floor(values.min() * 20) / 20, np.ceil(values.max() * 20) / 20

    pt = 1 / 72
    longest = max(max(len(g) for g in sub["gene"]), 1)
    model_longest = max(len(labels[m]) for m in names)
    label_w = longest * 0.56 * fs_gene * pt + 0.06          # gene-name column, inches
    header_h = model_longest * 0.6 * fs_model * pt + 0.08   # names rotated 90°
    footer_h = 0.55                                         # colour bar + its label
    avail_h = page_h - header_h - footer_h
    min_row_h = 1.4 * fs_gene * pt
    n_blocks = next(b for b in range(1, n + 1) if avail_h / np.ceil(n / b) >= min_row_h)
    rows = int(np.ceil(n / n_blocks))
    gap = 0.12                                              # between a block and the next names
    margin = 0.04                                           # keep the last column off the edge
    block_w = (page_w - 2 * margin - n_blocks * (label_w + gap) + gap) / n_blocks
    cell_w = block_w / len(names)
    if cell_w < 1.3 * fs_model * pt:
        raise SystemExit(f"{n} genes do not fit on {page_w}×{page_h} in: use --heatmap-top or a bigger page")
    block_w = min(block_w, len(names) * 0.35)               # keep cells from getting too wide
    row_h = avail_h / rows
    used_w = n_blocks * (label_w + block_w + gap) - gap
    x0 = (page_w - used_w) / 2

    fig = plt.figure(figsize=(page_w, page_h))
    for b in range(n_blocks):
        block = sub.iloc[b * rows:(b + 1) * rows]
        left = x0 + b * (label_w + block_w + gap) + label_w
        ax = fig.add_axes([left / page_w, (footer_h + avail_h - rows * row_h) / page_h,
                           block_w / page_w, rows * row_h / page_h])
        im = draw_block(ax, block, names, labels, rows, vmin, vmax, annotate, fs_gene, fs_model, 90)
    cax_w = min(2.6, used_w * 0.5)
    cax = fig.add_axes([(page_w - cax_w) / 2 / page_w, 0.34 / page_h, cax_w / page_w, 0.09 / page_h])
    cbar = fig.colorbar(im, cax=cax, orientation="horizontal")
    cbar.set_label("Per-gene Pearson $r$ (pooled out-of-fold)", fontsize=7, color=INK, labelpad=2)
    cbar.ax.tick_params(labelsize=6, length=2, pad=1.5)
    cbar.outline.set_visible(False)

    path = out.with_name(out.name + "_heatmap_page")
    for ext in ("png", "pdf"):
        fig.savefig(path.with_suffix(f".{ext}"), dpi=300)  # no bbox crop: exact page size
    sub.drop(columns="mean_r").to_csv(path.with_suffix(".csv"), index=False)
    print(f"→ {path}.png / .pdf / .csv  ({n} genes, {n_blocks} blocks × {rows} rows, "
          f"{page_w}×{page_h} in)")


def combined_figure(df, panels, labels, colours, lim, out, page_w, page_h, top):
    """
    2×2 paper figure at print size: panels a–c are the three paired scatters, d is a heatmap
    of the `top` genes significant in every model, with r printed in each cell.
    """
    if len(panels) != 3:
        raise SystemExit(f"--combined needs exactly 3 scatter panels (got {len(panels)})")
    names = list(labels)
    sub, n_shared = shared_genes(df, names, top)
    if len(sub) == 0:
        raise SystemExit("No gene is significant in every model")

    fs = {"point": 2.5, "stats": 6, "legend": 5.5, "title": 7.5}
    with plt.rc_context({"font.size": 7, "axes.labelsize": 7, "xtick.labelsize": 6.5,
                         "ytick.labelsize": 6.5, "axes.linewidth": 0.6,
                         "xtick.major.width": 0.6, "ytick.major.width": 0.6,
                         "xtick.major.size": 2.5, "ytick.major.size": 2.5}):
        fig = plt.figure(figsize=(page_w, page_h))
        cell_w, cell_h = page_w / 2, page_h / 2
        left_pad, bottom_pad, top_pad = 0.52, 0.4, 0.3      # inches: y label, x label, title
        legend_w = 1.08                                     # legend beside the axes, never over points
        side = min(cell_w - left_pad - legend_w, cell_h - bottom_pad - top_pad)
        legend_outside = True

        def place(col, row, w, h, left, bottom):            # inches within a cell → figure fraction
            x = col * cell_w + left
            y = (1 - row) * cell_h + bottom
            return fig.add_axes([x / page_w, y / page_h, w / page_w, h / page_h])

        for i, (x, y) in enumerate(panels):
            col, row = i % 2, i // 2
            ax = place(col, row, side, side, left_pad, bottom_pad)
            scatter_panel(ax, df, x, y, labels, colours, lim, fs=fs, legend_outside=legend_outside,
                          title=f"$\\bf{{{'abc'[i]}}}$  {labels[y]} vs {labels[x]}")
            ax.set_xticks(np.arange(np.ceil(lim[0] * 5) / 5, lim[1] + 1e-9, 0.2))
            ax.set_yticks(ax.get_xticks())

        # d: heatmap of the top genes significant in every model
        n = len(sub)
        vals = sub[[f"{m}_r" for m in names]].to_numpy()
        vmin, vmax = np.floor(vals.min() * 20) / 20, np.ceil(vals.max() * 20) / 20
        col_w, label_w = 0.6, 0.62
        header_h = 0.11                                     # model names above the cells
        hm_bottom = 0.1                                     # no x label below: use that space too
        hm_w, hm_h = col_w * len(names), side + bottom_pad - hm_bottom - header_h
        hm_left = (cell_w - label_w - hm_w) / 2 + label_w
        ax = place(1, 1, hm_w, hm_h, hm_left, hm_bottom)
        row_pt = hm_h / n * 72                              # fit gene names to the row height
        draw_block(ax, sub, names, labels, n, vmin, vmax, True, min(6, row_pt * 0.75), 6.5, 0)
        ax.set_xticks(range(len(names)), [labels[m] for m in names], ha="center", fontsize=6.5)
        what = f"top {n} of {n_shared}" if n < n_shared else f"all {n}"
        # same baseline as panel c's title: the axes top + model-name header + default pad
        ax.set_title(f"$\\bf{{d}}$  Significant in all models ({what})", loc="left",
                     fontsize=fs["title"], color="#0b0b0b", x=-label_w / hm_w)

    path = out.with_name(out.name + "_combined")
    for ext in ("png", "pdf"):
        fig.savefig(path.with_suffix(f".{ext}"), dpi=300)  # no bbox crop: exact page size
    sub.drop(columns="mean_r").to_csv(path.with_suffix(".csv"), index=False)
    print(f"→ {path}.png / .pdf / .csv  (2×2, {n} genes in d, {page_w}×{page_h} in)")


def journal_figure(df, panels, labels, colours, lim, out, page_w, top):
    """
    Journal figure at print size, page_w inches wide: the three paired scatters (a-c) in one
    row, each with its stats inside the empty top-left corner and its legend below, and under
    them the `top` genes significant in every model as a transposed heatmap (d), one row per
    model and one column per gene, with r printed in each cell.
    """
    if len(panels) != 3:
        raise SystemExit(f"--journal needs exactly 3 scatter panels (got {len(panels)})")
    names = list(labels)
    sub, n_shared = shared_genes(df, names, top)
    if len(sub) == 0:
        raise SystemExit("No gene is significant in every model")

    fs = {"point": 3, "stats": 6.5, "legend": 6.5, "title": 8}
    # inches
    cell_w = page_w / 3
    left_pad, right_pad = 0.5, 0.06                         # y label + ticks | gap to next panel
    side = cell_w - left_pad - right_pad
    title_h, xlabel_h, legend_h = 0.28, 0.3, 1.12           # above axes | x label | stats + legend
    label_w, hm_right = 0.62, 0.05                          # model names | right margin
    n = len(sub)
    cell = (page_w - label_w - hm_right) / n                # square-ish heatmap cells
    row_h = min(cell, 0.2)
    hm_title_h, hm_names_h = 0.26, 0.7                      # title | rotated gene names below
    hm_h = row_h * len(names)
    page_h = (title_h + side + xlabel_h + legend_h) + (hm_title_h + hm_h + hm_names_h)

    with plt.rc_context({"font.size": 7, "axes.labelsize": 7, "xtick.labelsize": 6.5,
                         "ytick.labelsize": 6.5, "axes.linewidth": 0.6,
                         "xtick.major.width": 0.6, "ytick.major.width": 0.6,
                         "xtick.major.size": 2.5, "ytick.major.size": 2.5}):
        fig = plt.figure(figsize=(page_w, page_h))

        def axes_at(left, top, w, h):                       # inches from the top-left corner
            return fig.add_axes([left / page_w, 1 - (top + h) / page_h, w / page_w, h / page_h])

        for i, (x, y) in enumerate(panels):
            ax = axes_at(i * cell_w + left_pad, title_h, side, side)
            scatter_panel(ax, df, x, y, labels, colours, lim, fs=fs, legend_below=True,
                          title=f"$\\bf{{{'abc'[i]}}}$  {labels[y]} vs {labels[x]}")
            ax.set_title(ax.get_title(loc="left"), loc="left", x=-0.3 / side,  # over the y label
                         fontsize=fs["title"], color="#0b0b0b")
            ticks = np.arange(-0.2, lim[1] + 1e-9, 0.2)     # no label at the lower limit: crowded
            ax.set_xticks(ticks)
            ax.set_yticks(ticks)

        # d: one row per model, one column per gene
        vals = sub[[f"{m}_r" for m in names]].to_numpy().T
        vmin, vmax = np.floor(vals.min() * 20) / 20, np.ceil(vals.max() * 20) / 20
        top_d = title_h + side + xlabel_h + legend_h + hm_title_h
        ax = axes_at(label_w, top_d, cell * n, hm_h)
        ax.imshow(vals, cmap=R_CMAP, vmin=vmin, vmax=vmax, aspect="auto", interpolation="nearest")
        ax.set_xticks(np.arange(n + 1) - 0.5, minor=True)
        ax.set_yticks(np.arange(len(names) + 1) - 0.5, minor=True)
        ax.grid(which="minor", color="white", lw=0.8)
        ax.tick_params(which="minor", length=0)
        ax.tick_params(axis="both", length=0, pad=1.5)
        for spine in ax.spines.values():
            spine.set_visible(False)
        ax.set_yticks(range(len(names)), [labels[m] for m in names], fontsize=6.5)
        ax.set_xticks(range(n), sub["gene"], rotation=90, fontsize=6.5, fontstyle="italic")
        mid = (vmin + vmax) / 2
        for j in range(len(names)):
            for k in range(n):
                v = vals[j, k]
                ax.text(k, j, f"{v:.2f}", ha="center", va="center", fontsize=5.5,
                        color="white" if v > mid else "#0b0b0b")
        what = f"top {n} of {n_shared}" if n < n_shared else f"all {n}"
        ax.set_title(f"$\\bf{{d}}$  Significant in all models ({what}), per-gene $r$", loc="left",
                     fontsize=fs["title"], color="#0b0b0b", x=-label_w / (cell * n), pad=4)

    path = out.with_name(out.name + "_journal")
    for ext in ("png", "pdf"):
        fig.savefig(path.with_suffix(f".{ext}"), dpi=300)  # no bbox crop: exact page size
    sub.drop(columns="mean_r").to_csv(path.with_suffix(".csv"), index=False)
    print(f"→ {path}.png / .pdf / .csv  ({n} genes in d, {page_w}×{page_h:.2f} in)")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--per-gene", required=True, help="per_gene.csv from scripts.compare_models")
    parser.add_argument("--reference", default="baseline=Clinical", metavar="COLUMN=LABEL")
    parser.add_argument("--model", action="append", required=True, metavar="COLUMN=LABEL",
                        help="model plotted against the reference (repeatable, in colour order)")
    parser.add_argument("--pair", action="append", default=[], metavar="A,B",
                        help="extra panel plotting model B against model A (repeatable)")
    parser.add_argument("--out", default=None, help="output path without extension")
    parser.add_argument("--heatmap", action="store_true",
                        help="also draw the heatmap of genes significant in every model")
    parser.add_argument("--heatmap-rows", type=int, default=60, help="max genes per heatmap block")
    parser.add_argument("--heatmap-top", type=int, default=0, help="keep only the N best genes (0 = all)")
    parser.add_argument("--annotate", action="store_true", help="print r in each heatmap cell")
    parser.add_argument("--heatmap-page", default=None, metavar="W,H",
                        help="instead lay the heatmap out to fill W×H inches at print size "
                             "(paper: 5.95,6.65 = text block minus caption)")
    parser.add_argument("--combined", default=None, metavar="W,H",
                        help="also write a 2×2 print-size figure (3 scatters + top-N heatmap), "
                             "e.g. 5.95,5.45 for the paper")
    parser.add_argument("--combined-top", type=int, default=20, help="genes in the 2×2 heatmap panel")
    parser.add_argument("--journal", type=float, default=None, metavar="W",
                        help="also write the journal layout W inches wide (3 scatters in a row, "
                             "transposed top-N heatmap below; e.g. 5.95)")
    args = parser.parse_args()

    df = pd.read_csv(args.per_gene)
    ref, ref_label = parse_named(args.reference)
    models = [parse_named(m) for m in args.model]
    labels = {ref: ref_label, **dict(models)}
    if len(labels) > len(COLOURS):
        raise SystemExit(f"At most {len(COLOURS)} models (reference included)")
    colours = {name: COLOURS[i] for i, name in enumerate(labels)}
    for name in labels:
        for col in (f"{name}_r", f"{name}_significant"):
            if col not in df.columns:
                raise SystemExit(f"{col} not in {args.per_gene}")

    panels = [(ref, name) for name, _ in models]
    for pair in args.pair:
        a, b = pair.split(",")
        if a not in labels or b not in labels:
            raise SystemExit(f"--pair {pair}: both models must be given with --reference/--model")
        panels.append((a, b))

    r_all = df[[f"{n}_r" for n in labels]].to_numpy()
    pad = 0.05
    lim = [np.floor((np.nanmin(r_all) - pad) * 10) / 10, np.ceil((np.nanmax(r_all) + pad) * 10) / 10]

    plt.rcParams.update({
        "font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
        "axes.edgecolor": INK, "axes.labelcolor": INK, "xtick.color": INK, "ytick.color": INK,
    })
    fig, axes = plt.subplots(1, len(panels), figsize=(4.2 * len(panels), 4.4), squeeze=False)
    for ax, (x, y) in zip(axes[0], panels):
        scatter_panel(ax, df, x, y, labels, colours, lim)
    fig.tight_layout()

    out = Path(args.out) if args.out else (
        Path("outputs/plots/gene_correlation") / Path(args.per_gene).parent.name)
    out.parent.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(out.with_suffix(f".{ext}"), dpi=200, bbox_inches="tight")
    print(f"→ {out}.png / .pdf  ({len(df)} genes, {len(panels)} panels)")

    if args.combined:
        page_w, page_h = (float(v) for v in args.combined.split(","))
        combined_figure(df, panels, labels, colours, lim, out, page_w, page_h, args.combined_top)
    if args.journal:
        journal_figure(df, panels, labels, colours, lim, out, args.journal, args.combined_top)
    if args.heatmap_page:
        page_w, page_h = (float(v) for v in args.heatmap_page.split(","))
        heatmap_page(df, labels, out, page_w, page_h, args.heatmap_top, args.annotate)
    elif args.heatmap:
        heatmap(df, labels, out, args.heatmap_rows, args.heatmap_top, args.annotate)


if __name__ == "__main__":
    main()
