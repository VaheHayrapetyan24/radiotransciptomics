"""
Shared pieces for the self-supervised encoder pretraining scripts
(scripts/ssl_pretraining/cpc3d.py, rotation.py, rpl.py).

Each pretext model takes the encoder as ``model.encoder`` and returns
``(loss, accuracy_or_None)`` from ``model(*batch)``. ``pretrain`` runs AdamW +
per-epoch cosine LR, saves the encoder weights whenever the epoch loss improves,
and stops early on the monitored loss: the training loss by default, or with
``monitor="val"`` the loss on a hold-out (validation) loader. The hold-out loader is
evaluated and logged every epoch, and every epoch's metrics are written to
``<save_path stem>_history.csv``.
"""

from __future__ import annotations

import argparse
import csv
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
    parser.add_argument("--holdout-frac", type=float, default=0.0,
                        help="Fraction of volumes held out as a validation set (0 = train on all)")
    parser.add_argument("--monitor", choices=("train", "val"), default="train",
                        help="Loss used for checkpointing and early stopping")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    return parser


def volume_paths(data_dir: str) -> list[Path]:
    paths = sorted(Path(data_dir).glob("*.npy"))
    if not paths:
        raise FileNotFoundError(f"No .npy volumes in {data_dir}")
    return paths


def split_paths(paths: list[Path], holdout_frac: float, seed: int = 42):
    """Random volume-level split into (train, hold-out); one volume per patient."""
    if holdout_frac <= 0:
        return list(paths), []
    rng = torch.Generator().manual_seed(seed)
    order = torch.randperm(len(paths), generator=rng).tolist()
    n_holdout = max(1, round(holdout_frac * len(paths)))
    holdout = sorted(paths[i] for i in order[:n_holdout])
    train = sorted(paths[i] for i in order[n_holdout:])
    return train, holdout


def make_loader(dataset, batch_size: int, num_workers: int, train: bool = True):
    return torch.utils.data.DataLoader(dataset, batch_size=batch_size, shuffle=train,
                                       num_workers=num_workers, drop_last=train)


@torch.no_grad()
def evaluate(model: nn.Module, loader, device: str) -> tuple[float, float | None]:
    """Sample-weighted mean loss and accuracy of ``model`` (in eval mode) over ``loader``."""
    model.eval()
    loss_sum = acc_sum = 0.0
    n = 0
    has_acc = False
    for batch in loader:
        batch = [t.to(device, non_blocking=True) for t in
                 (batch if isinstance(batch, (list, tuple)) else [batch])]
        loss, acc = model(*batch)
        b = batch[0].shape[0]
        loss_sum += loss.item() * b
        if acc is not None:
            acc_sum += float(acc) * b
            has_acc = True
        n += b
    model.train()
    return loss_sum / n, (acc_sum / n if has_acc else None)


def pretrain(
    model: nn.Module,
    loader: torch.utils.data.DataLoader,
    epochs: int,
    save_path: str | Path,
    lr: float = 1e-4,
    weight_decay: float = 1e-4,
    patience: int = 50,
    device: str = "cuda",
    val_loader: torch.utils.data.DataLoader | None = None,
    monitor: str = "train",
) -> nn.Module:
    """Train ``model`` (which holds ``model.encoder``) and return the encoder."""
    if monitor == "val" and val_loader is None:
        raise ValueError("monitor='val' needs a val_loader (set --holdout-frac > 0)")
    model = model.to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    stopper = EarlyStopping(patience=patience, mode="min", min_delta=0.0)
    save_path = Path(save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)
    history_path = save_path.with_name(save_path.stem + "_history.csv")
    history_file = open(history_path, "w", newline="")
    history = csv.writer(history_file)
    history.writerow(["epoch", "lr", "train_loss", "train_acc", "val_loss", "val_acc", "saved"])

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
        epoch_acc = epoch_acc_sum / n_acc if n_acc else None
        acc_str = f"  acc={epoch_acc:.3f}" if epoch_acc is not None else ""
        val_loss = val_acc = None
        if val_loader is not None:
            val_loss, val_acc = evaluate(model, val_loader, device)
            acc_str += f"  val_loss={val_loss:.4f}"
            acc_str += f"  val_acc={val_acc:.3f}" if val_acc is not None else ""
        logger.info(f"epoch {epoch}/{epochs}  loss={epoch_loss:.4f}{acc_str}")

        stop = stopper(val_loss if monitor == "val" else epoch_loss, epoch)
        saved = stopper.best_epoch == epoch
        if saved:
            torch.save(model.encoder.state_dict(), save_path)
        history.writerow([epoch, scheduler.get_last_lr()[0], epoch_loss, epoch_acc,
                          val_loss, val_acc, int(saved)])
        history_file.flush()
        if stop:
            logger.info(f"Early stopping at epoch {epoch} (best epoch {stopper.best_epoch})")
            break

    history_file.close()
    logger.info(f"Best encoder (epoch {stopper.best_epoch}, {monitor} loss {stopper.best_score:.4f}) "
                f"→ {save_path}")
    logger.info(f"Per-epoch history → {history_path}")
    return model.encoder
