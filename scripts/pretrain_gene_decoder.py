"""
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
    uv run python -m scripts.preprocessing.prepare_tcga_rnaseq --download   # once
    uv run python -m scripts.pretrain_gene_decoder
    uv run python -m scripts.pretrain_gene_decoder --vocab-size 3000 --n-latents 8 --epochs 300
"""

from __future__ import annotations

import argparse
import logging
import math
import os
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from models.gene_decoder import GeneDecoder, RNAEncoder
from utils.config import DEFAULT_CONFIG, REPO_ROOT, load_config, set_seed, setup_logging
from utils.data.tcga import load_tcga_log
from utils.training.trainer import count_trainable_parameters

logger = logging.getLogger("pretrain_gene_decoder")


def parse_args():
    parser = argparse.ArgumentParser(description="Masked-expression pretraining of the gene decoder on TCGA")
    parser.add_argument("--config", default=DEFAULT_CONFIG, help="Model dims + log base come from here")
    parser.add_argument("--data", default="data/tcga_lung/tcga_lung_fpkm.npz")
    parser.add_argument("--save-path", default="pretrained_models/gene_decoder_tcga_lung.pt")
    parser.add_argument("--vocab-size", type=int, default=4000, help="Most variable TCGA genes kept")
    parser.add_argument("--n-query", type=int, default=1000, help="Genes decoded per step")
    parser.add_argument("--n-latents", type=int, default=8, help="K latent tokens (decoder memory)")
    parser.add_argument("--encoder-hidden", type=int, default=512)
    parser.add_argument("--mask-ratio", type=float, default=0.5)
    parser.add_argument("--detection-floor", default="auto",
                        help="FPKM below this → 0, mimicking GSE103584's NA cutoff. "
                             "'auto' = smallest detected GSE value, 0 = off")
    parser.add_argument("--holdout-frac", type=float, default=0.1)
    parser.add_argument("--epochs", type=int, default=300)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--eval-every", type=int, default=10)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    return parser.parse_args()


def load_tcga(args, log_base: float, min_detected_frac: float):
    """(train expression, hold-out expression, vocabulary, detection floor). The expression is
    restricted to the ``vocab_size`` most variable detected genes and z-scored on train."""
    expr, detected, genes, project, floor = load_tcga_log(args.data, log_base, args.detection_floor)
    genes = np.array(genes)

    # patient-level hold-out, stratified by project
    rng = np.random.default_rng(args.seed)
    is_holdout = np.zeros(len(expr), dtype=bool)
    for tcga_project in np.unique(project):
        project_rows = np.flatnonzero(project == tcga_project)
        is_holdout[rng.choice(project_rows, size=int(round(args.holdout_frac * len(project_rows))),
                              replace=False)] = True
    is_train = ~is_holdout

    detected_genes = np.flatnonzero(detected[is_train].mean(axis=0) >= min_detected_frac)
    variance = expr[np.ix_(is_train, detected_genes)].var(axis=0, ddof=1)
    vocab = np.sort(detected_genes[np.argsort(-variance, kind="stable")[:args.vocab_size]])
    logger.info(f"TCGA: {len(expr)} patients ({is_train.sum()} train / {is_holdout.sum()} hold-out) | "
                f"{len(genes)} genes → {len(detected_genes)} detected in ≥{min_detected_frac:.0%} → "
                f"vocab {len(vocab)} most variable")

    vocab_expr = expr[:, vocab]
    train_mean, train_std = vocab_expr[is_train].mean(axis=0), vocab_expr[is_train].std(axis=0, ddof=1)
    vocab_expr = (vocab_expr - train_mean) / np.maximum(train_std, 1e-6)
    return (torch.tensor(vocab_expr[is_train], dtype=torch.float32),
            torch.tensor(vocab_expr[is_holdout], dtype=torch.float32),
            [str(gene) for gene in genes[vocab]], floor)


@torch.no_grad()
def evaluate(rna_encoder, gene_decoder, expression, n_query, mask_ratio, device, seed=0):
    """Masked-gene MSE / R² on held-out patients (fixed masks, all genes decoded in chunks)."""
    rna_encoder.eval()
    gene_decoder.eval()
    generator = torch.Generator().manual_seed(seed)
    keep = torch.rand(expression.shape, generator=generator) >= mask_ratio
    gene_order = torch.randperm(expression.size(1), generator=generator)
    expression, keep = expression.to(device), keep.to(device)
    latents = rna_encoder(expression, keep)
    preds = torch.empty_like(expression)
    for start in range(0, expression.size(1), n_query):
        gene_idx = gene_order[start:start + n_query].to(device)
        preds[:, gene_idx] = gene_decoder(latents, gene_idx)
    masked = ~keep
    mse = F.mse_loss(preds[masked], expression[masked]).item()
    variance = expression[masked].var().item()
    # per-gene Pearson across held-out patients on the full prediction
    preds_c, targets_c = preds - preds.mean(0), expression - expression.mean(0)
    gene_r = (preds_c * targets_c).sum(0) / (preds_c.norm(dim=0) * targets_c.norm(dim=0) + 1e-8)
    return {"masked_mse": mse, "masked_r2": 1 - mse / variance, "mean_gene_r": gene_r.mean().item()}


def main():
    setup_logging()
    args = parse_args()
    set_seed(args.seed, deterministic=False)
    cfg = load_config(Path(args.config).resolve())
    os.chdir(REPO_ROOT)
    model_cfg, data_cfg = cfg["model"], cfg["data"]

    expression_train, expression_holdout, vocab, floor = load_tcga(
        args, data_cfg.get("rnaseq_log_base", 10), data_cfg.get("min_detected_frac", 0.0))
    vocab_size = len(vocab)
    n_query = min(args.n_query, vocab_size)
    device = args.device

    rna_encoder = RNAEncoder(vocab_size, model_cfg["d_model"], args.n_latents, args.encoder_hidden,
                             model_cfg["dropout"]).to(device)
    gene_decoder = GeneDecoder(vocab_size, model_cfg["d_model"], model_cfg["nhead"],
                               model_cfg["num_decoder_layers"], model_cfg["dim_feedforward"],
                               model_cfg["dropout"], model_cfg.get("activation", "gelu")).to(device)
    params = list(rna_encoder.parameters()) + list(gene_decoder.parameters())
    logger.info(f"RNAEncoder {count_trainable_parameters(rna_encoder):,} params | "
                f"GeneDecoder {count_trainable_parameters(gene_decoder):,} params")

    optimizer = torch.optim.AdamW(params, lr=args.lr, weight_decay=args.weight_decay)
    total_steps = args.epochs * math.ceil(len(expression_train) / args.batch_size)
    warmup_steps = max(1, int(0.05 * total_steps))

    def lr_factor(step: int) -> float:   # linear warmup, then cosine decay
        if step < warmup_steps:
            return (step + 1) / warmup_steps
        return 0.5 * (1 + math.cos(math.pi * (step - warmup_steps) / max(1, total_steps - warmup_steps)))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_factor)

    for epoch in range(1, args.epochs + 1):
        rna_encoder.train()
        gene_decoder.train()
        perm = torch.randperm(len(expression_train))
        loss_sum, n_seen = 0.0, 0
        for start in range(0, len(expression_train), args.batch_size):
            batch = expression_train[perm[start:start + args.batch_size]].to(device)
            keep = torch.rand_like(batch) >= args.mask_ratio
            gene_idx = torch.randperm(vocab_size, device=device)[:n_query]
            preds = gene_decoder(rna_encoder(batch, keep), gene_idx)
            masked = ~keep[:, gene_idx]
            loss = F.mse_loss(preds[masked], batch[:, gene_idx][masked])
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            optimizer.step()
            scheduler.step()
            loss_sum += loss.item() * len(batch)
            n_seen += len(batch)

        if epoch % args.eval_every == 0 or epoch in (1, args.epochs):
            holdout_metrics = evaluate(rna_encoder, gene_decoder, expression_holdout, n_query,
                                       args.mask_ratio, device)
            logger.info(f"Epoch {epoch:04d} | train masked MSE {loss_sum / n_seen:.4f} | hold-out "
                        f"masked MSE {holdout_metrics['masked_mse']:.4f} "
                        f"(R² {holdout_metrics['masked_r2']:.3f}) | "
                        f"mean per-gene r {holdout_metrics['mean_gene_r']:.3f} | "
                        f"lr {scheduler.get_last_lr()[0]:.2e}")

    holdout_metrics = evaluate(rna_encoder, gene_decoder, expression_holdout, n_query,
                               args.mask_ratio, device)
    save_path = Path(args.save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({
        "rna_encoder": rna_encoder.state_dict(),
        "gene_decoder": gene_decoder.state_dict(),
        "vocab": vocab,
        "arch": {"d_model": model_cfg["d_model"], "nhead": model_cfg["nhead"],
                 "num_decoder_layers": model_cfg["num_decoder_layers"],
                 "dim_feedforward": model_cfg["dim_feedforward"],
                 "activation": model_cfg.get("activation", "gelu"),
                 "n_latents": args.n_latents, "encoder_hidden": args.encoder_hidden},
        "preprocessing": {"log_base": data_cfg.get("rnaseq_log_base", 10), "detection_floor": floor,
                          "min_detected_frac": data_cfg.get("min_detected_frac", 0.0)},
        "holdout_metrics": holdout_metrics,
        "args": vars(args),
    }, save_path)
    logger.info(f"Saved {save_path} | vocab {vocab_size} genes | hold-out masked R² "
                f"{holdout_metrics['masked_r2']:.3f}")


if __name__ == "__main__":
    main()
