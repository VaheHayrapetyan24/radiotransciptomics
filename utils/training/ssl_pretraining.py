"""
Shared pieces for the self-supervised encoder pretraining scripts
(scripts/ssl_pretraining/cpc3d.py, rotation.py, rpl.py).

Each pretext model takes the encoder as ``model.encoder`` and returns
``(loss, accuracy_or_None)`` from ``model(*batch)``. ``pretrain`` runs AdamW +
per-epoch cosine LR, saves the encoder weights whenever the epoch loss improves,
and stops early on the training loss (there is no validation split for SSL).
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

import torch
from torch import nn

from utils.training.early_stopping import EarlyStopping

logger = logging.getLogger(__name__)


def ssl_arg_parser(description: str, save_path: str, data_dir: str = "data/ssl_ct_idri_64",
                   epochs: int = 2000, batch_size: int = 16, lr: float = 1e-4,
                   patience: int = 50) -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--data-dir", default=data_dir, help="Folder of (C, D, D, D) .npy volumes")
    parser.add_argument("--save-path", default=save_path,
                        help="Where the encoder state_dict is written")
    parser.add_argument("--epochs", type=int, default=epochs)
    parser.add_argument("--batch-size", type=int, default=batch_size)
    parser.add_argument("--lr", type=float, default=lr)
    parser.add_argument("--patience", type=int, default=patience,
                        help="Early stopping on the training loss (epochs without improvement)")
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    return parser


def volume_paths(data_dir: str) -> list[Path]:
    paths = sorted(Path(data_dir).glob("*.npy"))
    if not paths:
        raise FileNotFoundError(f"No .npy volumes in {data_dir}")
    return paths


def make_loader(dataset, batch_size: int, num_workers: int):
    return torch.utils.data.DataLoader(dataset, batch_size=batch_size, shuffle=True,
                                       num_workers=num_workers, drop_last=True)


def pretrain(
    model: nn.Module,
    loader: torch.utils.data.DataLoader,
    epochs: int,
    save_path: str | Path,
    lr: float = 1e-4,
    weight_decay: float = 1e-4,
    patience: int = 50,
    device: str = "cuda",
) -> nn.Module:
    """Train ``model`` (which holds ``model.encoder``) and return the encoder."""
    model = model.to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    stopper = EarlyStopping(patience=patience, mode="min", min_delta=0.0)
    save_path = Path(save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)

    model.train()
    for epoch in range(1, epochs + 1):
        epoch_loss_sum = epoch_acc_sum = 0.0
        n_acc = 0
        for batch in loader:
            batch = [tensor.to(device, non_blocking=True) for tensor in
                     (batch if isinstance(batch, (list, tuple)) else [batch])]
            loss, acc = model(*batch)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            epoch_loss_sum += loss.item()
            if acc is not None:
                epoch_acc_sum += float(acc)
                n_acc += 1
        scheduler.step()

        epoch_loss = epoch_loss_sum / len(loader)
        acc_str = f"  acc={epoch_acc_sum / n_acc:.3f}" if n_acc else ""
        logger.info(f"epoch {epoch}/{epochs}  loss={epoch_loss:.4f}{acc_str}")

        stop = stopper(epoch_loss, epoch)
        if stopper.best_epoch == epoch:
            torch.save(model.encoder.state_dict(), save_path)
        if stop:
            logger.info(f"Early stopping at epoch {epoch} (best epoch {stopper.best_epoch})")
            break

    logger.info(f"Best encoder (epoch {stopper.best_epoch}, loss {stopper.best_score:.4f}) → {save_path}")
    return model.encoder
