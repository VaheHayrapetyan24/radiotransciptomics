"""
Training loop for the RadiogenomicsTransformer.

  - Combined loss (MSE + per-sample / per-gene Pearson + variance [+ alignment])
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

import torch
from torch import nn
from torch.optim.lr_scheduler import CosineAnnealingLR, LinearLR, SequentialLR
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm

from utils.evaluation.metrics import compute_metrics
from utils.training.early_stopping import EarlyStopping
from utils.training.engine import run_epoch
from utils.training.losses import RadiogenomicsLoss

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


def count_trainable_parameters(model: nn.Module) -> int:
    return sum(param.numel() for param in model.parameters() if param.requires_grad)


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
    """
    ``stage``: "joint" (expression + alignment loss), "align" (two-stage step 1: alignment
    loss only) or "queries" (two-stage step 2: expression loss, only gene queries train).
    ``alignment_weight`` is the weight of the latent alignment loss (0 = off); the caller
    decides it (it depends on residual mode and the head, see train.py).
    """

    def __init__(
        self,
        model: nn.Module,
        train_loader: DataLoader,
        val_loader: DataLoader | None,
        cfg: dict,
        device: str = "cuda",
        output_dir: Path | None = None,
        alignment_weight: float = 0.0,
        stage: str = "joint",
    ):
        train_cfg = cfg["training"]
        pretrain_cfg = cfg.get("gene_pretraining", {}) or {}
        two_stage_cfg = train_cfg.get("two_stage", {}) or {}
        self.model = model.to(device)
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.device = device
        self.stage = stage
        self.grad_clip = train_cfg.get("gradient_clip", 1.0)

        pretrained_decoder = bool(pretrain_cfg.get("checkpoint"))
        if stage == "joint":
            self.epochs = train_cfg["epochs"]
            self.criterion = RadiogenomicsLoss.from_config(
                train_cfg.get("loss"),
                alignment_weight=alignment_weight if pretrained_decoder else 0.0)
        elif stage == "align":
            # alignment loss only: the expression terms are still computed (and logged)
            # but carry zero weight
            self.epochs = two_stage_cfg.get("stage1_epochs") or train_cfg["epochs"]
            self.criterion = RadiogenomicsLoss(mse_weight=0.0, pearson_weight=0.0,
                                               pearson_gene_weight=0.0, variance_weight=0.0,
                                               alignment_weight=1.0)
        elif stage == "queries":
            self.epochs = two_stage_cfg.get("stage2_epochs") or train_cfg["epochs"]
            self.criterion = RadiogenomicsLoss.from_config(train_cfg.get("loss"),
                                                           alignment_weight=0.0)
        else:
            raise ValueError(f"Unknown training stage: {stage}")

        # ── Optimizer ─────────────────────────────────────────────────────────
        # Frozen params have requires_grad=False and are left out.
        # A trainable pretrained image encoder and a pretrained gene decoder each
        # get their own (usually lower) learning rate; the zero-initialised
        # residual gate gets a higher one (training.gate_learning_rate).
        base_lr = train_cfg["learning_rate"]
        if stage == "align":
            base_lr = two_stage_cfg.get("stage1_learning_rate") or base_lr
        image_encoder = getattr(model, "image_encoder", None)
        image_encoder_param_ids = ({id(param) for param in image_encoder.parameters()}
                                   if image_encoder is not None else set())
        decoder_param_ids = ({id(param) for param in model.decoder_parameters()}
                             if pretrained_decoder else set())
        gate_params = model.gate_parameters()
        gate_param_ids = {id(param) for param in gate_params}
        trainable = [param for param in model.parameters() if param.requires_grad]
        image_encoder_params = [param for param in trainable if id(param) in image_encoder_param_ids]
        decoder_params = [param for param in trainable if id(param) in decoder_param_ids]
        grouped_ids = image_encoder_param_ids | decoder_param_ids | gate_param_ids
        other_params = [param for param in trainable if id(param) not in grouped_ids]
        param_groups = [{"params": other_params, "lr": base_lr}]
        if image_encoder_params:
            param_groups.append({"params": image_encoder_params,
                                 "lr": train_cfg.get("image_encoder_learning_rate", base_lr)})
        if decoder_params:
            param_groups.append({"params": decoder_params,
                                 "lr": pretrain_cfg.get("decoder_learning_rate", base_lr)})
        if gate_params:
            param_groups.append({"params": gate_params,
                                 "lr": train_cfg.get("gate_learning_rate", 5e-3)})
        if stage == "queries":
            # only the gene queries are trainable; they get their own LR / weight decay
            param_groups = [{"params": trainable,
                             "lr": two_stage_cfg.get("stage2_learning_rate") or base_lr,
                             "weight_decay": two_stage_cfg.get("stage2_weight_decay", 0.0)}]
        self.optimizer = torch.optim.AdamW(param_groups, weight_decay=train_cfg["weight_decay"])

        total_steps = self.epochs * len(train_loader)
        warmup_steps = int(round(train_cfg.get("warmup_frac", 0.1) * total_steps))
        self.scheduler = build_warmup_cosine(self.optimizer, total_steps, warmup_steps)

        # ── Validation / early stopping ──────────────────────────────────────
        early_stop_cfg = train_cfg.get("early_stopping", {}) or {}
        monitor = early_stop_cfg.get("monitor", "val_pearson")
        if monitor not in MONITORS:
            raise ValueError(f"early_stopping.monitor must be one of {list(MONITORS)}")
        self.monitor_key, higher_is_better = MONITORS[monitor]
        self.early_stopping = EarlyStopping(
            patience=early_stop_cfg.get("patience", 20),
            mode="max" if higher_is_better else "min",
            min_delta=early_stop_cfg.get("min_delta", 1e-5),
        )

        # ── Paths / logging ──────────────────────────────────────────────────
        output_dir = Path(output_dir or ".")
        self.checkpoint_dir = output_dir / train_cfg.get("checkpoint_dir", "checkpoints")
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)
        self.log_dir = output_dir / train_cfg.get("log_dir", "logs")
        self.log_dir.mkdir(parents=True, exist_ok=True)
        self.writer = SummaryWriter(log_dir=str(self.log_dir))

        self.best_score = float("nan")
        self.best_epoch = -1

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
        image_encoder = getattr(self.model, "image_encoder", None)
        if image_encoder is None:
            return ""
        params = list(image_encoder.parameters())
        weight_norm = float(torch.nn.utils.parameters_to_vector(params).norm())
        grads = [param.grad for param in params if param.grad is not None]
        grad_norm = float(torch.nn.utils.get_total_norm(grads)) if grads else 0.0
        self.writer.add_scalar("ImageEncoder/grad_norm", grad_norm, epoch)
        self.writer.add_scalar("ImageEncoder/weight_norm", weight_norm, epoch)
        return f" | img_grad={grad_norm:.3f} img_w={weight_norm:.1f}"

    # ── Main loop ────────────────────────────────────────────────────────────

    def _fit_loop(self) -> int:
        for epoch in range(1, self.epochs + 1):
            epoch_start = time.time()

            progress_bar = tqdm(self.train_loader, desc=f"Epoch {epoch:03d} [train]",
                                leave=False, dynamic_ncols=True)

            def show_progress(loss_dict):
                progress_bar.set_postfix(loss=f"{loss_dict['loss'].item():.4f}",
                                         lr=f"{self.scheduler.get_last_lr()[0]:.2e}")

            train_epoch = run_epoch(progress_bar, self.model, self.criterion, self.device,
                                    optimizer=self.optimizer, scheduler=self.scheduler,
                                    grad_clip=self.grad_clip, progress=show_progress)
            train_sample_pearson = compute_metrics(
                train_epoch.preds, train_epoch.targets)["mean_per_sample_pearson"]

            self.writer.add_scalar("Loss/train", train_epoch.avg_loss, epoch)
            self.writer.add_scalar("Pearson/train_sample", train_sample_pearson, epoch)
            for group_idx, lr in enumerate(self.scheduler.get_last_lr()):
                self.writer.add_scalar(f"LR[{group_idx}]", lr, epoch)

            message = f"Epoch {epoch:03d}/{self.epochs} | train_loss={train_epoch.avg_loss:.4f}"
            stop = False

            if self.val_loader is not None:
                val_epoch = run_epoch(self.val_loader, self.model, self.criterion, self.device)
                val_metrics = compute_metrics(val_epoch.preds, val_epoch.targets)
                val_metrics["loss"] = val_epoch.avg_loss
                score = val_metrics[self.monitor_key]

                self.writer.add_scalar("Loss/val", val_epoch.avg_loss, epoch)
                self.writer.add_scalar("Pearson/val_gene", val_metrics["mean_per_gene_pearson"], epoch)
                self.writer.add_scalar("Pearson/val_sample", val_metrics["mean_per_sample_pearson"], epoch)
                self.writer.add_scalar("R2/val", val_metrics["mean_per_gene_r2"], epoch)

                stop = self.early_stopping(score, epoch)
                if self.early_stopping.best_epoch == epoch:
                    self.best_score, self.best_epoch = score, epoch
                    self._save("best_model.pt", epoch)

                message += (f" | val_loss={val_epoch.avg_loss:.4f}"
                            f" | val_pearson_gene={val_metrics['mean_per_gene_pearson']:.4f}"
                            f" | val_pearson_sample={val_metrics['mean_per_sample_pearson']:.4f}"
                            f" | best {self.monitor_key}={self.best_score:.4f}@{self.best_epoch}")

            lrs = " ".join(f"{lr:.2e}" for lr in self.scheduler.get_last_lr())
            message += (f" | lr={lrs} | t={time.time() - epoch_start:.1f}s"
                        + self._log_image_encoder(epoch))
            logger.info(message)

            if stop:
                logger.info(f"Early stopping at epoch {epoch} (best epoch {self.best_epoch})")
                break
        return epoch

    def train(self) -> dict:
        """Run training. Returns the checkpoint to evaluate, the best validation score
        (NaN without validation) and the epoch of that checkpoint."""
        logger.info(f"Starting training [{self.stage}] for {self.epochs} epochs | trainable params: "
                    f"{count_trainable_parameters(self.model):,}"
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
            checkpoint = self.checkpoint_dir / "best_model.pt"
        else:
            checkpoint = self._save("interrupted_model.pt" if interrupted else "final_model.pt",
                                    last_epoch)

        return {
            "checkpoint": checkpoint,
            "best_score": self.best_score,
            "best_epoch": self.best_epoch if self.val_loader is not None else last_epoch,
        }
