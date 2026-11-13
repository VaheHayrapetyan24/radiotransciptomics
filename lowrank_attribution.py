#!/usr/bin/env python3
"""
Occlusion attribution for a trained low-rank-head run (model.head: lowrank).

The low-rank head has no gene→token attention. Instead, for every fold and token
group, the group's input features of the TEST patients are replaced by the train-set
mean (for the CNN image token: the train-set mean encoder output) and the model is
re-run. The change it causes is

  Δs  (patients × k)  in the standardised scores
  Δy  = (Δs ⊙ scale) @ W  (patients × genes), exact, because the axes W are fixed

Writes to <run>/attribution/:
  token_axis_effect.csv   mean |Δs| per token × axis         (how much a token moves an axis)
  token_gene_effect.csv   mean |Δy| per token × gene          (how much a token moves a gene)
  token_gain.csv          pooled gain over the offset (expression scale, as in residual_gain.txt)
                          with each token occluded, and the
                          drop against the full model (paired patient bootstrap CI):
                          which tokens carry the predictive gain
  axis_gain.csv           the same with one score set to 0 instead of a token occluded:
                          which TCGA axes carry the gain
  axis_top_genes.csv      top positive / negative gene loadings of each axis (fold 0)
  summary.txt

Usage:
  uv run python lowrank_attribution.py outputs/run_1794508104
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

import train  # noqa: E402  (reuses the exact data pipeline of the run)
from train import (FMCIB_GROUP, TCGAAxes, add_fmcib_components, build_split_datasets,  # noqa: E402
                   build_transformer_model, feature_idx, fmcib_names, load_aligned_data,
                   load_config, load_fmcib_features, make_kfold_splits, make_offset_fn,
                   shuffle_imaging, _pooled_gene_r)


def prepare(cfg: dict, seed: int):
    """Same steps as train.main, up to the per-fold datasets (no alignment targets)."""
    icfg, dcfg = cfg.get("imaging", {}) or {}, cfg["data"]
    rcfg = cfg.get("residual") or {}
    gcfg = cfg.get("gene_pretraining") or {}
    data = load_aligned_data(
        ct_features_path=dcfg["ct_features_path"], radiomic_features_path=icfg["radiomics_csv"],
        rnaseq_path=dcfg["rnaseq_path"], patient_id_col=dcfg.get("sample_id_col", "Case ID"),
        log_base=dcfg.get("rnaseq_log_base", 10))
    n_folds = int(cfg["training"].get("kfold", 1) or 1)
    if n_folds < 2:
        raise ValueError("expects a k-fold run")
    splits = make_kfold_splits(len(data["sample_ids"]), n_folds, dcfg.get("train_frac", 0.85),
                               dcfg.get("val_frac", 0.0), seed)

    patch_map = None
    use_fmcib = icfg.get("enabled", False) and icfg.get("encoder", "cnn") == "fmcib"
    if use_fmcib:
        data["fmcib"] = load_fmcib_features(icfg["fmcib_features"], data["sample_ids"])
    elif icfg.get("enabled", False):
        patch_dir = Path(icfg.get("patch_cache_dir", "data/ct_patches"))
        patch_map = {f.stem: str(f) for f in sorted(patch_dir.glob("R01-*.npy"))}

    candidate_genes = None
    if gcfg.get("checkpoint") and gcfg.get("restrict_hvg_to_vocab", True):
        vocab = torch.load(gcfg["checkpoint"], map_location="cpu", weights_only=False)["vocab"]
        candidate_genes = set(vocab)
    clinical_cols = (feature_idx(cfg, data["radiomic_names"], "clinical")
                     if rcfg.get("enabled", False) or icfg.get("shuffle_control", False) else None)
    tcga = (TCGAAxes(rcfg.get("tcga_path", "data/tcga_lung/tcga_lung_fpkm.npz"),
                     dcfg.get("rnaseq_log_base", 10))
            if rcfg.get("axes", "tcga") == "tcga" else None)
    if tcga is not None:
        candidate_genes = (set(tcga.genes) if candidate_genes is None
                           else candidate_genes & set(tcga.genes))
    offset_fn = make_offset_fn(cfg, data, tcga, seed)
    if rcfg.get("enabled", False) and rcfg.get("network_inputs", "all") == "imaging":
        for g in cfg["tokenizer"]["feature_groups"]:
            if g["name"].startswith("clinical_"):
                g["enabled"] = False
    if icfg.get("shuffle_control", False):
        imaging_cols = np.setdiff1d(np.arange(len(data["radiomic_names"])), clinical_cols)
        patch_map = shuffle_imaging(data, patch_map, imaging_cols, seed)
    n_fmcib = int(icfg.get("fmcib_pca", 16))
    if use_fmcib:
        cfg["tokenizer"]["feature_groups"].append(
            {"name": FMCIB_GROUP, "enabled": True, "keywords": fmcib_names(n_fmcib)})

    for fold, (idx_train, idx_val, idx_test) in enumerate(splits):
        fold_data = add_fmcib_components(data, idx_train, n_fmcib) if use_fmcib else data
        train_ds, _, test_ds, meta = build_split_datasets(
            fold_data, idx_train, idx_val, idx_test,
            radiomic_scaler=dcfg.get("radiomic_scaler", "robust"),
            rnaseq_scaler=dcfg.get("rnaseq_scaler", "standard"),
            n_hvg=dcfg.get("n_hvg", 2000),
            cancer_gene_list_path=dcfg.get("cancer_gene_list"),
            min_detected_frac=dcfg.get("min_detected_frac", 0.0),
            patch_map=patch_map, train_transform=None,
            candidate_genes=candidate_genes, train_latents=None, offset_fn=offset_fn)
        yield fold, train_ds, test_ds, meta


def stack(ds, key):
    return torch.stack([ds[i][key] for i in range(len(ds))]) if key in ds[0] else None


@torch.no_grad()
def scores_of(model, x, patch, device, img_override=None, zero_axis=None):
    """Standardised scores (n, k), optionally with the image token replaced or one score zeroed."""
    hook = None
    if img_override is not None:
        hook = model.image_encoder.register_forward_hook(
            lambda m, i, o: img_override.to(o.device).expand_as(o))
    try:
        out = []
        for s in range(0, len(x), 16):
            p = None if patch is None else patch[s:s + 16].to(device)
            out.append(model(x[s:s + 16].to(device), p)["scores"].cpu())
    finally:
        if hook is not None:
            hook.remove()
    s = torch.cat(out)
    if zero_axis is not None:
        s[:, zero_axis] = 0.0
    return s


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run_dir")
    ap.add_argument("--device", default=None)
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--top-genes", type=int, default=15)
    args = ap.parse_args()

    run_dir = Path(args.run_dir).resolve()
    cfgs = [p for p in run_dir.glob("*.yaml")]
    if len(cfgs) != 1:
        raise SystemExit(f"expected one config .yaml in {run_dir}, found {len(cfgs)}")
    cfg = load_config(str(cfgs[0]))
    os.chdir(ROOT)
    if cfg["model"].get("head", "decoder") != "lowrank":
        raise SystemExit("this run does not use model.head: lowrank")
    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    seed = cfg["project"].get("seed", 42)
    residual = (cfg.get("residual") or {}).get("enabled", False)

    out_dir = run_dir / "attribution"
    out_dir.mkdir(exist_ok=True)

    per_fold = []      # dicts with per-fold arrays
    max_dev = 0.0
    saved_gain = None
    gain_txt = run_dir / "residual_gain.txt"
    if gain_txt.exists():
        import re
        m = re.search(r"gain\s*:\s*([+-][\d.]+)", gain_txt.read_text())
        saved_gain = float(m.group(1)) if m else None
    for fold, train_ds, test_ds, meta in prepare(cfg, seed):
        model = build_transformer_model(cfg, meta["radiomic_names"], meta["n_genes"])
        model.set_lowrank_axes(meta["lowrank_axes"], meta["lowrank_score_scale"])
        ckpt = torch.load(run_dir / f"fold_{fold}" / "checkpoints" / "final_model.pt",
                          map_location="cpu", weights_only=True)
        model.load_state_dict(ckpt["model_state"])
        model.to(device).eval()

        x_te, x_tr = stack(test_ds, "ct_features"), train_ds.ct_features
        p_te = stack(test_ds, "ct_patch")
        off = stack(test_ds, "offset")
        y = stack(test_ds, "rnaseq").numpy()
        off = np.zeros_like(y) if off is None else off.numpy()
        W = model.axes.cpu().numpy()                       # (k, G)
        scale = model.score_scale.cpu().numpy()            # (k,)
        # bind this fold's W and scale now (a plain closure would see the last fold's)
        to_genes = lambda s, W=W, scale=scale: (s.numpy() * scale) @ W   # noqa: E731
        inv = meta["rnaseq_scaler"].inverse_transform       # pooled r is on the expression scale

        base = scores_of(model, x_te, p_te, device)
        # reproduction check against the saved test predictions
        saved = pd.read_csv(run_dir / f"fold_{fold}" / "test_predictions.csv", index_col="sample_id")
        pred = off + to_genes(base)
        saved = saved.loc[test_ds.sample_ids, [f"Pred {g}" for g in meta["gene_names"]]].to_numpy()
        max_dev = max(max_dev, float(np.abs(pred - saved).max()))

        tokens = list(model.tokenizer.group_names)
        occl = {}
        for name, idx in zip(model.tokenizer.group_names, model.tokenizer.group_indices):
            x = x_te.clone()
            x[:, idx] = x_tr[:, idx].mean(0)
            occl[name] = scores_of(model, x, p_te, device)
        if model.use_image_encoder:
            p_tr = stack(train_ds, "ct_patch")
            with torch.no_grad():
                emb = torch.cat([model.image_encoder(p_tr[s:s + 16].to(device)).cpu()
                                 for s in range(0, len(p_tr), 16)]).mean(0, keepdim=True)
            occl["ct_patch_cnn"] = scores_of(model, x_te, p_te, device, img_override=emb)
            tokens.append("ct_patch_cnn")
        per_fold.append({
            "fold": fold, "genes": list(meta["gene_names"]), "tokens": tokens, "W": W,
            "scale": scale, "y": y, "off": off, "base": base,
            "occl": occl, "to_genes": to_genes, "inv": inv, "ids": list(test_ds.sample_ids)})
        print(f"fold {fold}: {len(test_ds)} test patients, {len(tokens)} tokens, k={W.shape[0]}")

    print(f"max |reproduced − saved prediction| = {max_dev:.2e}")
    if max_dev > 1e-3:
        raise SystemExit("predictions do not reproduce the saved run; stopping")

    tokens = per_fold[0]["tokens"]
    k = per_fold[0]["W"].shape[0]
    genes = [g for g in per_fold[0]["genes"] if all(g in f["genes"] for f in per_fold[1:])]
    axes_names = [f"axis{i + 1}" for i in range(k)]

    # ── effect sizes ────────────────────────────────────────────────────────
    tok_axis = pd.DataFrame(0.0, index=tokens, columns=axes_names)
    tok_gene = pd.DataFrame(0.0, index=tokens, columns=genes)
    n_tot = sum(len(f["ids"]) for f in per_fold)
    for f in per_fold:
        col = [f["genes"].index(g) for g in genes]
        for t in tokens:
            ds = f["occl"][t] - f["base"]
            tok_axis.loc[t] += ds.abs().sum(0).numpy() / n_tot
            tok_gene.loc[t] += np.abs(f["to_genes"](ds)[:, col]).sum(0) / n_tot
    tok_axis.to_csv(out_dir / "token_axis_effect.csv", float_format="%.5f")
    tok_gene.to_csv(out_dir / "token_gene_effect.csv", float_format="%.5f")

    # ── which tokens / axes carry the gain ──────────────────────────────────
    def assemble(variant):
        """Pooled (P, O, T, fold_of) on common genes for a function fold → scores."""
        P, O, T, F = [], [], [], []
        for f in per_fold:
            col = [f["genes"].index(g) for g in genes]
            # undo the fold's target scaling before pooling the folds, as residual_gain does
            P.append(f["inv"](f["off"] + f["to_genes"](variant(f)))[:, col])
            O.append(f["inv"](f["off"])[:, col]); T.append(f["inv"](f["y"])[:, col])
            F += [f["fold"]] * len(f["ids"])
        return np.vstack(P), np.vstack(O), np.vstack(T), np.asarray(F)

    Pf, O, T, fold_of = assemble(lambda f: f["base"])
    by_fold = [np.flatnonzero(fold_of == q) for q in np.unique(fold_of)]
    rng = np.random.default_rng(seed)
    boots = [np.concatenate([rng.choice(ix, len(ix)) for ix in by_fold]) for _ in range(args.n_boot)]
    r = lambda P, i: _pooled_gene_r(P[i], T[i], fold_of[i]).mean()  # noqa: E731
    r_off_full = r(O, slice(None))
    r_off_b = np.array([r(O, i) for i in boots])
    r_full_b = np.array([r(Pf, i) for i in boots])
    gain_full = r(Pf, slice(None)) - r_off_full
    if saved_gain is not None and abs(gain_full - saved_gain) > 5e-4:
        raise SystemExit(f"full-model gain {gain_full:+.4f} does not match residual_gain.txt "
                         f"({saved_gain:+.4f}); stopping")

    def gain_table(variants: dict, label: str):
        rows = []
        for name, fn in variants.items():
            Pv = assemble(fn)[0]
            gain = r(Pv, slice(None)) - r_off_full
            v_b = np.array([r(Pv, i) for i in boots])
            drop_b = r_full_b - v_b
            rows.append({label: name, "gain_without": gain,
                         "drop_vs_full": gain_full - gain,
                         "drop_ci_low": np.percentile(drop_b, 2.5),
                         "drop_ci_high": np.percentile(drop_b, 97.5)})
        return pd.DataFrame(rows).sort_values("drop_vs_full", ascending=False)

    tok_gain = gain_table({t: (lambda f, t=t: f["occl"][t]) for t in tokens}, "token")
    tok_gain.to_csv(out_dir / "token_gain.csv", index=False, float_format="%.5f")

    def zero(f, a):
        s = f["base"].clone(); s[:, a] = 0.0
        return s
    ax_gain = gain_table({axes_names[a]: (lambda f, a=a: zero(f, a)) for a in range(k)}, "axis")
    ax_gain.to_csv(out_dir / "axis_gain.csv", index=False, float_format="%.5f")

    # ── what the axes are ───────────────────────────────────────────────────
    W0, g0 = per_fold[0]["W"], per_fold[0]["genes"]
    # are the axes the same in every fold? (|cosine| on common genes, sign is arbitrary)
    cos = []
    for f in per_fold[1:]:
        c0 = [g0.index(g) for g in genes]; c1 = [f["genes"].index(g) for g in genes]
        A, B = W0[:, c0], f["W"][:, c1]
        cos.append(np.abs((A * B).sum(1) / (np.linalg.norm(A, axis=1) * np.linalg.norm(B, axis=1))))
    min_cos = np.min(cos, axis=0)
    rows = []
    for a in range(k):
        order = np.argsort(W0[a])
        rows.append({"axis": axes_names[a], "min_abs_cos_across_folds": min_cos[a],
                     "top_positive": " ".join(g0[i] for i in order[::-1][:args.top_genes]),
                     "top_negative": " ".join(g0[i] for i in order[:args.top_genes])})
    top = pd.DataFrame(rows)
    top.to_csv(out_dir / "axis_top_genes.csv", index=False, float_format="%.4f")

    # ── summary ─────────────────────────────────────────────────────────────
    lines = [
        f"Occlusion attribution — {run_dir.name} ({'residual' if residual else 'no offset'}, "
        f"{len(per_fold)} folds, {n_tot} test patients, {len(genes)} genes, k={k})",
        f"reproduction of saved predictions: max |diff| {max_dev:.1e}",
        f"pooled gain of the full model over the offset: {gain_full:+.4f}",
        "",
        "Tokens, by how much of the gain is lost when the token is occluded (train-mean input):",
        tok_gain.to_string(index=False, float_format=lambda v: f"{v:+.4f}"),
        "",
        "Mean |Δ standardised score| per token (top 3 axes):",
    ]
    for t in tok_axis.index:
        s = tok_axis.loc[t].sort_values(ascending=False)
        lines.append(f"  {t:24s} total {s.sum():.3f} | " +
                     ", ".join(f"{a} {v:.3f}" for a, v in s.head(3).items()))
    lines += ["", "Axes, by how much of the gain is lost when the score is set to 0:",
              ax_gain.head(8).to_string(index=False, float_format=lambda v: f"{v:+.4f}"), "",
              "Top-loading genes of those axes (fold 0):"]
    for a in ax_gain["axis"].head(5):
        row = top.set_index("axis").loc[a]
        lines.append(f"  {a} (min |cos| across folds {row.min_abs_cos_across_folds:.2f})")
        lines.append(f"    + {row.top_positive}")
        lines.append(f"    − {row.top_negative}")
    lines += ["", "Genes most moved by each token (mean |Δ expression|, z-scored units):"]
    for t in tok_gene.index:
        s = tok_gene.loc[t].sort_values(ascending=False).head(8)
        lines.append(f"  {t:24s} " + ", ".join(f"{g} {v:.3f}" for g, v in s.items()))
    text = "\n".join(lines)
    (out_dir / "summary.txt").write_text(text + "\n")
    print(text)
    print(f"\nWritten to {out_dir}")


if __name__ == "__main__":
    main()
