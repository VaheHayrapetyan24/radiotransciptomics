"""
pretrain_gene_decoder.py
─────────────────────────────────────────────────────────────────────────────
Stage A of gene-side pretraining (see FEATURES.md): a masked-expression
autoencoder on TCGA-LUAD + TCGA-LUSC RNA-seq.

    expression (masked) ──RNAEncoder──► K latent tokens ──GeneDecoder──► expression

The GeneDecoder has exactly the shape of the RadiogenomicsTransformer's gene
decoder (d_model, nhead, num_decoder_layers, dim_feedforward and dropout are read
from the same config), so train.py can load it by gene name.

Every step:
  - each patient hides ``mask_ratio`` of its genes (input set to 0, flag = 0)
  - a random subset of ``n_query`` genes is decoded (same size as the downstream
    HVG set, which keeps memory bounded and matches the fine-tuning setting)
  - loss = MSE on the decoded genes that were masked

No GSE103584 expression values are used here, only its gene names (through
prepare_tcga_rnaseq.py), so nothing from the downstream test folds can leak.
A held-out slice of TCGA patients is used only to log reconstruction quality;
the model trains for a fixed number of epochs and the final weights are saved.

Usage
    python preprocessing/prepare_tcga_rnaseq.py --download   # once
    python pretrain_gene_decoder.py
    python pretrain_gene_decoder.py --vocab-size 3000 --n-latents 8 --epochs 300
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import argparse
import logging
import math
import random

import numpy as np
import torch
import torch.nn.functional as F
import yaml

from models.gene_decoder import GeneDecoder, RNAEncoder

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s",
                    datefmt="%H:%M:%S")
logger = logging.getLogger("pretrain_gene_decoder")


def parse_args():
    p = argparse.ArgumentParser(description="Masked-expression pretraining of the gene decoder on TCGA")
    p.add_argument("--config", default="configs/config.yaml", help="Model dims + log base come from here")
    p.add_argument("--data", default="data/tcga_lung/tcga_lung_fpkm.npz")
    p.add_argument("--save-path", default="pretrained_models/gene_decoder_tcga_lung.pt")
    p.add_argument("--vocab-size", type=int, default=4000, help="Most variable TCGA genes kept")
    p.add_argument("--n-query", type=int, default=1000, help="Genes decoded per step")
    p.add_argument("--n-latents", type=int, default=8, help="K latent tokens (decoder memory)")
    p.add_argument("--encoder-hidden", type=int, default=512)
    p.add_argument("--mask-ratio", type=float, default=0.5)
    p.add_argument("--detection-floor", default="auto",
                   help="FPKM below this → 0, mimicking GSE103584's NA cutoff. "
                        "'auto' = smallest detected GSE value, 0 = off")
    p.add_argument("--holdout-frac", type=float, default=0.1)
    p.add_argument("--epochs", type=int, default=300)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--weight-decay", type=float, default=1e-4)
    p.add_argument("--eval-every", type=int, default=10)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    return p.parse_args()


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def load_tcga(args, log_base: float, min_detected_frac: float):
    z = np.load(args.data, allow_pickle=False)
    expr, genes, project = z["expr"].astype(np.float64), z["genes"].astype(str), z["project"].astype(str)

    floor = float(z["gse_min_detected"]) if args.detection_floor == "auto" else float(args.detection_floor)
    if floor > 0:
        frac = float((expr[expr > 0] < floor).mean())
        expr = np.where(expr < floor, 0.0, expr)
        logger.info(f"Detection floor {floor:.4g} FPKM: {frac:.1%} of non-zero values set to 0")
    detected = expr > 0
    expr = np.log1p(expr) / np.log(log_base)

    # patient-level hold-out, stratified by project
    rng = np.random.default_rng(args.seed)
    hold = np.zeros(len(expr), dtype=bool)
    for proj in np.unique(project):
        idx = np.flatnonzero(project == proj)
        hold[rng.choice(idx, size=int(round(args.holdout_frac * len(idx))), replace=False)] = True
    tr, ho = ~hold, hold

    keep = np.flatnonzero(detected[tr].mean(axis=0) >= min_detected_frac)
    var = expr[np.ix_(tr, keep)].var(axis=0, ddof=1)
    vocab = np.sort(keep[np.argsort(-var, kind="stable")[:args.vocab_size]])
    logger.info(f"TCGA: {len(expr)} patients ({tr.sum()} train / {ho.sum()} hold-out) | "
                f"{len(genes)} genes → {len(keep)} detected in ≥{min_detected_frac:.0%} → "
                f"vocab {len(vocab)} most variable")

    x = expr[:, vocab]
    mu, sd = x[tr].mean(axis=0), x[tr].std(axis=0, ddof=1)
    x = (x - mu) / np.maximum(sd, 1e-6)
    return (torch.tensor(x[tr], dtype=torch.float32), torch.tensor(x[ho], dtype=torch.float32),
            [str(g) for g in genes[vocab]], floor)


@torch.no_grad()
def evaluate(enc, dec, x, n_query, mask_ratio, device, seed=0):
    """Masked-gene MSE / R² on held-out patients (fixed masks, all genes decoded in chunks)."""
    enc.eval(); dec.eval()
    g = torch.Generator().manual_seed(seed)
    keep = torch.rand(x.shape, generator=g) >= mask_ratio
    order = torch.randperm(x.size(1), generator=g)
    x_d, keep_d = x.to(device), keep.to(device)
    lat = enc(x_d, keep_d)
    pred = torch.empty_like(x_d)
    for i in range(0, x.size(1), n_query):
        idx = order[i:i + n_query].to(device)
        pred[:, idx] = dec(lat, idx)
    masked = ~keep_d
    mse = F.mse_loss(pred[masked], x_d[masked]).item()
    var = x_d[masked].var().item()
    # per-gene Pearson across held-out patients on the full prediction
    pc, tc = pred - pred.mean(0), x_d - x_d.mean(0)
    r = (pc * tc).sum(0) / (pc.norm(dim=0) * tc.norm(dim=0) + 1e-8)
    return {"masked_mse": mse, "masked_r2": 1 - mse / var, "mean_gene_r": r.mean().item()}


def main():
    args = parse_args()
    set_seed(args.seed)
    with open(args.config) as f:
        cfg = yaml.safe_load(f)
    m, d = cfg["model"], cfg["data"]

    x_tr, x_ho, vocab, floor = load_tcga(args, d.get("rnaseq_log_base", 10),
                                         d.get("min_detected_frac", 0.0))
    V = len(vocab)
    n_query = min(args.n_query, V)
    device = args.device

    enc = RNAEncoder(V, m["d_model"], args.n_latents, args.encoder_hidden, m["dropout"]).to(device)
    dec = GeneDecoder(V, m["d_model"], m["nhead"], m["num_decoder_layers"],
                      m["dim_feedforward"], m["dropout"], m.get("activation", "gelu")).to(device)
    params = list(enc.parameters()) + list(dec.parameters())
    logger.info(f"RNAEncoder {sum(p.numel() for p in enc.parameters()):,} params | "
                f"GeneDecoder {sum(p.numel() for p in dec.parameters()):,} params")

    opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=args.weight_decay)
    steps_per_epoch = math.ceil(len(x_tr) / args.batch_size)
    total = args.epochs * steps_per_epoch
    warm = max(1, int(0.05 * total))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: (s + 1) / warm if s < warm else 0.5 * (1 + math.cos(math.pi * (s - warm) / max(1, total - warm))))

    for epoch in range(1, args.epochs + 1):
        enc.train(); dec.train()
        perm = torch.randperm(len(x_tr))
        tot, n = 0.0, 0
        for i in range(0, len(x_tr), args.batch_size):
            xb = x_tr[perm[i:i + args.batch_size]].to(device)
            keep = torch.rand_like(xb) >= args.mask_ratio
            gene_idx = torch.randperm(V, device=device)[:n_query]
            pred = dec(enc(xb, keep), gene_idx)
            masked = ~keep[:, gene_idx]
            loss = F.mse_loss(pred[masked], xb[:, gene_idx][masked])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step(); sched.step()
            tot += loss.item() * len(xb); n += len(xb)

        if epoch % args.eval_every == 0 or epoch in (1, args.epochs):
            ev = evaluate(enc, dec, x_ho, n_query, args.mask_ratio, device)
            logger.info(f"Epoch {epoch:04d} | train masked MSE {tot / n:.4f} | hold-out masked MSE "
                        f"{ev['masked_mse']:.4f} (R² {ev['masked_r2']:.3f}) | "
                        f"mean per-gene r {ev['mean_gene_r']:.3f} | lr {sched.get_last_lr()[0]:.2e}")

    ev = evaluate(enc, dec, x_ho, n_query, args.mask_ratio, device)
    out = Path(args.save_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    torch.save({
        "rna_encoder": enc.state_dict(),
        "gene_decoder": dec.state_dict(),
        "vocab": vocab,
        "arch": {"d_model": m["d_model"], "nhead": m["nhead"],
                 "num_decoder_layers": m["num_decoder_layers"],
                 "dim_feedforward": m["dim_feedforward"],
                 "activation": m.get("activation", "gelu"),
                 "n_latents": args.n_latents, "encoder_hidden": args.encoder_hidden},
        "preprocessing": {"log_base": d.get("rnaseq_log_base", 10), "detection_floor": floor,
                          "min_detected_frac": d.get("min_detected_frac", 0.0)},
        "holdout_metrics": ev,
        "args": vars(args),
    }, out)
    logger.info(f"Saved {out} | vocab {V} genes | hold-out masked R² {ev['masked_r2']:.3f}")


if __name__ == "__main__":
    main()
