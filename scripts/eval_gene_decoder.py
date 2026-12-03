"""
Train and hold-out metrics of a saved TCGA gene-decoder checkpoint (no training).

Rebuilds the exact train / hold-out split that scripts/pretrain_gene_decoder.py used
(same seed, hold-out fraction and preprocessing, all stored in the checkpoint), checks
that the gene vocabulary matches, and evaluates masked-gene MSE / R² and mean per-gene r
on both splits with the same fixed masks as the training script's ``evaluate``.

    uv run python -m scripts.eval_gene_decoder [--checkpoint ...] [--out ...]
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from models.gene_decoder import GeneDecoder, RNAEncoder
from scripts.pretrain_gene_decoder import evaluate, load_tcga


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--checkpoint", default="pretrained_models/gene_decoder_tcga_lung.pt")
    parser.add_argument("--out", default="outputs/pretraining_metrics/gene_decoder.json")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    cli = parser.parse_args()

    ckpt = torch.load(cli.checkpoint, map_location="cpu", weights_only=False)
    args = argparse.Namespace(**ckpt["args"])
    prep, arch = ckpt["preprocessing"], ckpt["arch"]

    expr_train, expr_holdout, vocab, _ = load_tcga(args, prep["log_base"], prep["min_detected_frac"])
    if vocab != list(ckpt["vocab"]):
        raise RuntimeError("Rebuilt vocabulary differs from the checkpoint's: split not reproduced")

    vocab_size = len(vocab)
    rna_encoder = RNAEncoder(vocab_size, arch["d_model"], arch["n_latents"], arch["encoder_hidden"], 0.0)
    gene_decoder = GeneDecoder(vocab_size, arch["d_model"], arch["nhead"], arch["num_decoder_layers"],
                               arch["dim_feedforward"], 0.0, arch["activation"])
    rna_encoder.load_state_dict(ckpt["rna_encoder"])
    gene_decoder.load_state_dict(ckpt["gene_decoder"])
    rna_encoder.to(cli.device)
    gene_decoder.to(cli.device)

    n_query = min(args.n_query, vocab_size)
    results = {
        "n_train": len(expr_train), "n_holdout": len(expr_holdout), "vocab_size": vocab_size,
        "mask_ratio": args.mask_ratio, "epochs": args.epochs,
        "train": evaluate(rna_encoder, gene_decoder, expr_train, n_query, args.mask_ratio, cli.device),
        "holdout": evaluate(rna_encoder, gene_decoder, expr_holdout, n_query, args.mask_ratio, cli.device),
        "holdout_stored_in_checkpoint": ckpt.get("holdout_metrics"),
    }
    out = Path(cli.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(results, indent=2))
    print(json.dumps(results, indent=2))
    print(f"→ {out}")


if __name__ == "__main__":
    main()
