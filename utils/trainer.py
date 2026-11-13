"""
trainer.py
─────────────────────────────────────────────────────────────────────────────
Training loop for the RadiogenomicsTransformer / CNN.

  - Combined loss (MSE + per-sample / per-gene Pearson + variance)
  - AdamW, linear warmup → cosine decay (torch SequentialLR), stepped per batch
  - Gradient clipping
  - Optional validation: when a val loader is given, the best model on the
    monitored metric is checkpointed and early stopping applies. Without a val
    loader the model trains for the full ``epochs`` and the final weights are saved.
  - TensorBoard logging
"""

from __future__ import annotations

import logging
import time
import warnings
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.optim.lr_scheduler import CosineAnnealingLR, LinearLR, SequentialLR
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm

from utils.early_stopping import EarlyStopping
from utils.losses import RadiogenomicsLoss
from utils.metrics import compute_metrics
from utils.runner import run_epoch

logger = logging.getLogger(__name__)

# SequentialLR passes `epoch` to its children internally, which triggers a
# spurious deprecation warning in torch (pytorch/pytorch#76113).
warnings.filterwarnings("ignore", message=r"The epoch parameter in `scheduler\.step\(\)`")

# metric name in config → (key in compute_metrics / val stats, higher is better)
MONITORS = {
    "val_pearson": ("mean_per_gene_pearson", True),
    "val_pearson_sample": ("mean_per_sample_pearson", True),
    "val_r2": ("mean_per_gene_r2", True),
    "val_loss": ("loss", False),
}


def build_warmup_cosine(optimizer, total_steps: int, warmup_steps: int,
                        eta_min: float = 1e-6, start_factor: float = 1e-3):
    """Linear warmup from ``start_factor * lr`` to ``lr`` over ``warmup_steps``,
    then cosine decay to ``eta_min`` over the remaining steps."""
    warmup_steps = max(1, min(warmup_steps, total_steps - 1))
    return SequentialLR(
        optimizer,
        schedulers=[
            LinearLR(optimizer, start_factor=start_factor, total_iters=warmup_steps),
            CosineAnnealingLR(optimizer, T_max=max(1, total_steps - warmup_steps),
                              eta_min=eta_min),
        ],
        milestones=[warmup_steps],
    )


class Trainer:
    def __init__(
        self,
        model: nn.Module,
        train_loader: DataLoader,
        val_loader: DataLoader | None,
        cfg: dict,
        device: str = "cuda",
        gene_names: list[str] | None = None,
        output_dir: Path | None = None,
    ):
        tcfg = cfg["training"]
        self.model = model.to(device)
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.device = device
        self.gene_names = gene_names
        self.epochs = tcfg["epochs"]
        self.grad_clip = tcfg.get("gradient_clip", 1.0)

        gcfg = cfg.get("gene_pretraining", {}) or {}
        pretrained_decoder = bool(gcfg.get("checkpoint"))
        self.criterion = RadiogenomicsLoss.from_config(
            tcfg.get("loss"),
            alignment_weight=gcfg.get("alignment_weight", 0.0) if pretrained_decoder else 0.0)

        # ── Optimizer ─────────────────────────────────────────────────────────
        # Frozen params have requires_grad=False and are left out.
        # A trainable pretrained image encoder and a pretrained gene decoder each
        # get their own (usually lower) learning rate; the zero-initialised
        # residual gate gets a higher one (training.gate_learning_rate).
        base_lr = tcfg["learning_rate"]
        enc = getattr(model, "image_encoder", None)
        enc_ids = {id(p) for p in enc.parameters()} if enc is not None else set()
        dec_ids = ({id(p) for p in model.decoder_parameters()}
                   if pretrained_decoder and hasattr(model, "decoder_parameters") else set())
        gate_params = model.gate_parameters() if hasattr(model, "gate_parameters") else []
        gate_ids = {id(p) for p in gate_params}
        enc_params = [p for p in model.parameters() if id(p) in enc_ids and p.requires_grad]
        dec_params = [p for p in model.parameters() if id(p) in dec_ids and p.requires_grad]
        other_params = [p for p in model.parameters()
                        if id(p) not in enc_ids | dec_ids | gate_ids and p.requires_grad]
        groups = [{"params": other_params, "lr": base_lr}]
        if enc_params:
            groups.append({"params": enc_params,
                           "lr": tcfg.get("image_encoder_learning_rate", base_lr)})
        if dec_params:
            groups.append({"params": dec_params,
                           "lr": gcfg.get("decoder_learning_rate", base_lr)})
        if gate_params:
            groups.append({"params": gate_params,
                           "lr": tcfg.get("gate_learning_rate", 5e-3)})
        self.optimizer = torch.optim.AdamW(groups, weight_decay=tcfg["weight_decay"])

        total_steps = self.epochs * len(train_loader)
        warmup_steps = int(round(tcfg.get("warmup_frac", 0.1) * total_steps))
        self.scheduler = build_warmup_cosine(self.optimizer, total_steps, warmup_steps)

        # ── Validation / early stopping ──────────────────────────────────────
        es_cfg = tcfg.get("early_stopping", {}) or {}
        monitor = es_cfg.get("monitor", "val_pearson")
        if monitor not in MONITORS:
            raise ValueError(f"early_stopping.monitor must be one of {list(MONITORS)}")
        self.monitor_key, higher_better = MONITORS[monitor]
        self.early_stopping = EarlyStopping(
            patience=es_cfg.get("patience", 20),
            mode="max" if higher_better else "min",
            min_delta=es_cfg.get("min_delta", 1e-5),
        )

        # ── Paths / logging ──────────────────────────────────────────────────
        output_dir = Path(output_dir or ".")
        self.checkpoint_dir = output_dir / tcfg.get("checkpoint_dir", "checkpoints")
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)
        self.log_dir = output_dir / tcfg.get("log_dir", "logs")
        self.log_dir.mkdir(parents=True, exist_ok=True)
        self.writer = SummaryWriter(log_dir=str(self.log_dir))

        self.best_score = float("nan")
        self.best_epoch = -1
        self.history: dict[str, list] = {
            "train_loss": [], "val_loss": [], "train_pearson": [], "val_score": [],
        }

    # ── Checkpointing ────────────────────────────────────────────────────────

    def _save(self, name: str, epoch: int) -> Path:
        path = self.checkpoint_dir / name
        torch.save({
            "epoch": epoch,
            "model_state": self.model.state_dict(),
            "optimizer": self.optimizer.state_dict(),
            "monitor": self.monitor_key,
            "score": self.best_score if name == "best_model.pt" else None,
        }, path)
        logger.info("Saved %s (epoch=%s)", path, epoch)
        return path

    # ── Image-encoder diagnostics ────────────────────────────────────────────

    def _log_image_encoder(self, epoch: int) -> str:
        enc = getattr(self.model, "image_encoder", None)
        if enc is None:
            return ""
        params = list(enc.parameters())
        w_norm = float(torch.nn.utils.parameters_to_vector(params).norm())
        grads = [p.grad for p in params if p.grad is not None]
        g_norm = float(torch.nn.utils.get_total_norm(grads)) if grads else 0.0
        self.writer.add_scalar("ImageEncoder/grad_norm", g_norm, epoch)
        self.writer.add_scalar("ImageEncoder/weight_norm", w_norm, epoch)
        return f" | img_grad={g_norm:.3f} img_w={w_norm:.1f}"

    # ── Main loop ────────────────────────────────────────────────────────────

    def _fit_loop(self):
        for epoch in range(1, self.epochs + 1):
            t0 = time.time()

            pbar = tqdm(self.train_loader, desc=f"Epoch {epoch:03d} [train]",
                        leave=False, dynamic_ncols=True)

            def progress(loss_dict):
                pbar.set_postfix(loss=f"{loss_dict['loss'].item():.4f}",
                                 lr=f"{self.scheduler.get_last_lr()[0]:.2e}")

            tr = run_epoch(pbar, self.model, self.criterion, self.device,
                           optimizer=self.optimizer, scheduler=self.scheduler,
                           grad_clip=self.grad_clip, progress=progress)
            train_ps = compute_metrics(tr.preds_np, tr.targets_np)["mean_per_sample_pearson"]

            self.writer.add_scalar("Loss/train", tr.avg_loss, epoch)
            self.writer.add_scalar("Pearson/train_sample", train_ps, epoch)
            for i, lr in enumerate(self.scheduler.get_last_lr()):
                self.writer.add_scalar(f"LR[{i}]", lr, epoch)
            self.history["train_loss"].append(tr.avg_loss)
            self.history["train_pearson"].append(train_ps)

            msg = f"Epoch {epoch:03d}/{self.epochs} | train_loss={tr.avg_loss:.4f}"
            stop = False

            if self.val_loader is not None:
                va = run_epoch(self.val_loader, self.model, self.criterion, self.device)
                vm = compute_metrics(va.preds_np, va.targets_np, self.gene_names)
                vm["loss"] = va.avg_loss
                score = vm[self.monitor_key]

                self.writer.add_scalar("Loss/val", va.avg_loss, epoch)
                self.writer.add_scalar("Pearson/val_gene", vm["mean_per_gene_pearson"], epoch)
                self.writer.add_scalar("Pearson/val_sample", vm["mean_per_sample_pearson"], epoch)
                self.writer.add_scalar("R2/val", vm["mean_per_gene_r2"], epoch)
                self.history["val_loss"].append(va.avg_loss)
                self.history["val_score"].append(score)

                stop = self.early_stopping(score, epoch)
                if self.early_stopping.best_epoch == epoch:
                    self.best_score, self.best_epoch = score, epoch
                    self._save("best_model.pt", epoch)

                msg += (f" | val_loss={va.avg_loss:.4f}"
                        f" | val_pearson_gene={vm['mean_per_gene_pearson']:.4f}"
                        f" | val_pearson_sample={vm['mean_per_sample_pearson']:.4f}"
                        f" | best {self.monitor_key}={self.best_score:.4f}@{self.best_epoch}")

            lrs = " ".join(f"{lr:.2e}" for lr in self.scheduler.get_last_lr())
            msg += f" | lr={lrs} | t={time.time() - t0:.1f}s" + self._log_image_encoder(epoch)
            logger.info(msg)

            if stop:
                logger.info(f"Early stopping at epoch {epoch} (best epoch {self.best_epoch})")
                break
        return epoch

    def train(self) -> dict:
        """Run training. Returns a dict with the checkpoint to evaluate."""
        n_params = sum(p.numel() for p in self.model.parameters() if p.requires_grad)
        logger.info(f"Starting training for {self.epochs} epochs | trainable params: {n_params:,}"
                    f" | validation: {'on' if self.val_loader is not None else 'off'}")
        last_epoch = 0
        interrupted = False
        try:
            last_epoch = self._fit_loop()
        except KeyboardInterrupt:
            interrupted = True
            logger.warning("Training interrupted by Ctrl+C.")
        finally:
            self.writer.close()

        if self.val_loader is not None and self.best_epoch > 0:
            ckpt = self.checkpoint_dir / "best_model.pt"
        else:
            name = "interrupted_model.pt" if interrupted else "final_model.pt"
            ckpt = self._save(name, last_epoch)

        return {
            "checkpoint": ckpt,
            "best_score": self.best_score,
            "best_epoch": self.best_epoch if self.val_loader is not None else last_epoch,
            "interrupted": interrupted,
            "history": self.history,
        }
