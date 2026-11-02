"""
trainer.py
─────────────────────────────────────────────────────────────────────────────
Training loop for the RadiogenomicsTransformer.

Features:
  - Mixed loss (MSE + Pearson)
  - AdamW optimizer with cosine LR schedule + linear warmup
  - Gradient clipping
  - Early stopping on val Pearson r
  - TensorBoard logging
  - Best-model checkpointing
  - Epoch-level progress bar (tqdm)
"""

from __future__ import annotations

import logging
import math
import signal
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm

from utils.losses import RadiogenomicsLoss
from utils.metrics import compute_metrics
from utils.runner import run_epoch

logger = logging.getLogger(__name__)


# ─────────────────────────────────────────────────────────────────────────────
# Learning rate scheduler: warmup + cosine decay
# ─────────────────────────────────────────────────────────────────────────────


class WarmupCosineSchedule:
    """
    Linear warmup for `warmup_steps` steps, then cosine decay to `eta_min`.
    Operates on a per-step basis (call `.step()` every optimizer step).
    """

    def __init__(
        self,
        optimizer: torch.optim.Optimizer,
        warmup_steps: int,
        total_steps: int,
        eta_min: float = 1e-6,
    ):
        self.optimizer = optimizer
        self.warmup_steps = warmup_steps
        self.total_steps = total_steps
        self.eta_min = eta_min
        self.base_lrs = [pg["lr"] for pg in optimizer.param_groups]
        self._step = 0

    def step(self):
        self._step += 1
        s = self._step
        for pg, base_lr in zip(self.optimizer.param_groups, self.base_lrs):
            if s < self.warmup_steps:
                # print(f"warmup {s} {self.warmup_steps}")
                pg["lr"] = base_lr * s / max(1, self.warmup_steps)
            else:
                progress = (s - self.warmup_steps) / max(
                    1, self.total_steps - self.warmup_steps
                )
                pg["lr"] = self.eta_min + 0.5 * (base_lr - self.eta_min) * (
                    1 + math.cos(math.pi * progress)
                )

    def get_lr(self) -> list[float]:
        return [p["lr"] for p in self.optimizer.param_groups]


# ─────────────────────────────────────────────────────────────────────────────
# Early stopping
# ─────────────────────────────────────────────────────────────────────────────


class EarlyStopping:
    def __init__(self, patience: int = 20, mode: str = "max", min_delta: float = 1e-5):
        self.patience = patience
        self.mode = mode
        self.min_delta = min_delta
        self.best_score = -np.inf if mode == "max" else np.inf
        self.counter = 0
        self.best_epoch = 0

    def __call__(self, score: float, epoch: int) -> bool:
        improved = (
            score > self.best_score + self.min_delta
            if self.mode == "max"
            else score < self.best_score - self.min_delta
        )
        if improved:
            self.best_score = score
            self.counter = 0
            self.best_epoch = epoch
            return False  # don't stop
        else:
            self.counter += 1
            return self.counter >= self.patience


# ─────────────────────────────────────────────────────────────────────────────
# Trainer
# ─────────────────────────────────────────────────────────────────────────────


class Trainer:
    def __init__(
        self,
        model: nn.Module,
        train_loader: DataLoader,
        val_loader: DataLoader,
        cfg: dict,
        device: str = "cuda",
        gene_names: list[str] | None = None,
        output_dir: Path | None = None,
    ):
        self.model = model.to(device)
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.cfg = cfg
        self.device = device
        self.gene_names = gene_names

        # ── Loss ──────────────────────────────────────────────────────────────
        loss_cfg = cfg["training"]["loss"]
        self.criterion = RadiogenomicsLoss(
            mse_weight=loss_cfg.get("mse_weight", 1.0),
            pearson_weight=loss_cfg.get("pearson_weight", 0.5),
            pearson_gene_weight=loss_cfg.get("pearson_gene_weight", 0.5),
            variance_weight=loss_cfg.get("variance_weight", 0.5),
        )

        # ── Optimizer ─────────────────────────────────────────────────────────
        # Use a lower LR for the pretrained image encoder than for the rest of
        # the model, while keeping the main transformer at the configured base LR.
        base_lr = cfg["training"]["learning_rate"]
        image_encoder_lr = cfg["training"].get("image_encoder_learning_rate", 1e-5)

        if hasattr(model, "image_encoder") and model.image_encoder is not None:
            encoder_params = list(model.image_encoder.parameters())
            other_params = [
                p for name, p in model.named_parameters() if "image_encoder" not in name
            ]
            self.optimizer = torch.optim.AdamW(
                [
                    {"params": encoder_params, "lr": image_encoder_lr},
                    {"params": other_params, "lr": base_lr},
                ],
                weight_decay=cfg["training"]["weight_decay"],
                betas=(0.9, 0.999),
            )
        else:
            self.optimizer = torch.optim.AdamW(
                model.parameters(),
                lr=base_lr,
                weight_decay=cfg["training"]["weight_decay"],
                betas=(0.9, 0.999),
            )

        # ── Scheduler ─────────────────────────────────────────────────────────
        total_steps = cfg["training"]["epochs"] * len(train_loader)
        self.scheduler = WarmupCosineSchedule(
            self.optimizer,
            warmup_steps=cfg["training"].get("warmup_steps", 200),
            total_steps=total_steps,
        )

        # ── Augmentation ──────────────────────────────────────────────────────
        self.augment_ct_patches = cfg["imaging"].get("augment_ct_patches", True)

        # ── Early stopping ────────────────────────────────────────────────────
        es_cfg = cfg["training"].get("early_stopping", {})
        self.early_stopping = EarlyStopping(
            patience=es_cfg.get("patience", 20),
            mode=es_cfg.get("mode", "max"),
        )
        self.monitor = es_cfg.get("monitor", "val_pearson")

        # ── Paths ─────────────────────────────────────────────────────────────
        self.checkpoint_dir = output_dir / Path(cfg["training"]["checkpoint_dir"])
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)
        self.log_dir = output_dir / Path(cfg["training"].get("log_dir", "outputs/logs"))
        self.log_dir.mkdir(parents=True, exist_ok=True)

        self.best_ckpt_path = self.checkpoint_dir / "best_model.pt"
        self.best_val_pearson = -np.inf
        self.best_epoch = 0
        self._orig_sigint_handler = None

        self.writer = SummaryWriter(log_dir=str(self.log_dir))
        self.grad_clip = cfg["training"].get("gradient_clip", 1.0)
        self.epochs = cfg["training"]["epochs"]

        self.history: dict[str, list] = {
            "train_loss": [],
            "val_loss": [],
            "train_pearson": [],
            "val_pearson": [],
        }

    def _save_best_checkpoint(self) -> Path:
        ckpt = {
            "epoch": self.best_epoch,
            "model_state": self.model.state_dict(),
            "optimizer": self.optimizer.state_dict(),
            "val_pearson": self.best_val_pearson,
        }
        torch.save(ckpt, str(self.best_ckpt_path))
        logger.info(
            "Saved best checkpoint to %s (epoch=%s, val_pearson=%.4f)",
            self.best_ckpt_path,
            self.best_epoch,
            self.best_val_pearson,
        )
        return self.best_ckpt_path

    def _handle_sigint(self, signum, frame):
        logger.warning("Ctrl+C received; saving best checkpoint and stopping training.")
        raise KeyboardInterrupt

    # ── One training epoch ────────────────────────────────────────────────────

    def _train_epoch(self, epoch: int) -> dict[str, float]:
        self.model.train()
        total_loss = total_mse = total_pearson = 0.0
        n_batches = len(self.train_loader)

        pbar = tqdm(
            self.train_loader,
            desc=f"Epoch {epoch:03d} [train]",
            leave=False,
            dynamic_ncols=True,
        )

        all_preds = []
        all_targets = []

        for batch in pbar:
            ct = batch["ct_features"].to(self.device)
            rna = batch["rnaseq"].to(self.device)
            patch = batch.get("ct_patch")
            if patch is not None:
                if self.augment_ct_patches:
                    patch = self.augment_ct_batch(patch)
                patch = patch.to(self.device)

            self.optimizer.zero_grad()
            try:
                out = self.model(ct_features=ct, ct_patch=patch)
                loss_dict = self.criterion(out["predictions"], rna)
                loss_dict["loss"].backward()
            except RuntimeError as e:
                if "out of memory" in str(e).lower():
                    print(
                        "\n[OOM] GPU ran out of memory during forward/backward pass.\n"
                        "  Fix: reduce batch_size or n_hvg in configs/config.yaml\n"
                        "  Current batch_size is in training.batch_size\n"
                    )
                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()
                    raise
                raise

            torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.grad_clip)
            self.optimizer.step()
            self.scheduler.step()

            # print(f"Loss dict {loss_dict}")

            total_loss += loss_dict["loss"].item()
            total_mse += loss_dict["mse_loss"].item()
            total_pearson += loss_dict["pearson_loss"].item()

            all_preds.append(out["predictions"].detach().cpu().numpy())
            all_targets.append(rna.cpu().numpy())

            postfix = {
                "loss": f"{loss_dict['loss'].item():.4f}",
            }
            for idx, lr in enumerate(self.scheduler.get_lr()):
                postfix[f"lr[{idx}]"] = f"{lr:.2e}"
            
            if "variance_loss" in loss_dict:
                postfix["var"] = f"{loss_dict['variance_loss'].item():.3f}"
            
            pbar.set_postfix(postfix)

        preds_np = np.vstack(all_preds)
        targets_np = np.vstack(all_targets)
        metrics = compute_metrics(preds_np, targets_np)

        return {
            "loss": total_loss / n_batches,
            "mse_loss": total_mse / n_batches,
            "pearson_loss": total_pearson / n_batches,
            "mean_per_sample_pearson": metrics["mean_per_sample_pearson"],
        }

    def augment_ct_batch(self, batch: torch.Tensor) -> torch.Tensor:
        # batch: (B, 2, P, P, P), ch0 = CT, ch1 = mask
        out = []
        for ct in batch:  # ct: (2, P, P, P)
            for dim in (1, 2, 3):
                if torch.rand(1).item() < 0.5:
                    ct = torch.flip(ct, dims=[dim])
            k = torch.randint(0, 4, (1,)).item()
            plane = [(1, 2), (1, 3), (2, 3)][torch.randint(0, 3, (1,)).item()]
            ct = torch.rot90(ct, k=k, dims=plane)
            out.append(ct)
        res = torch.stack(out)
        # print(f"Batch shape before {batch.shape}, after {res.shape}")
        return res

    # ── Validation epoch ──────────────────────────────────────────────────────

    @torch.no_grad()
    def _val_epoch(self, epoch: int) -> tuple[dict[str, float], np.ndarray, np.ndarray]:

        epoch_results = run_epoch(
            loader=self.val_loader,
            model=self.model,
            criterion=self.criterion,
            device=self.device,
        )
        # self.model.eval()
        # total_loss = total_mse = total_pearson = 0.0
        # n_batches = len(self.val_loader)

        # all_preds = []
        # all_targets = []

        # for batch in self.val_loader:
        #     ct = batch["ct_features"].to(self.device)
        #     rna = batch["rnaseq"].to(self.device)
        #     patch = batch.get("ct_patch")
        #     if patch is not None:
        #         patch = patch.to(self.device)

        #     out = self.model(ct, ct_patch=patch)
        #     loss_dict = self.criterion(out["predictions"], rna)

        #     total_loss += loss_dict["loss"].item()
        #     total_mse += loss_dict["mse_loss"].item()
        #     total_pearson += loss_dict["pearson_loss"].item()

        #     all_preds.append(out["predictions"].cpu().numpy())
        #     all_targets.append(rna.cpu().numpy())

        # preds_np = np.vstack(all_preds)
        # targets_np = np.vstack(all_targets)
        metrics = compute_metrics(
            epoch_results.preds_np, epoch_results.targets_np, self.gene_names
        )

        return (
            {
                "loss": epoch_results.avg_loss,
                "mse_loss": epoch_results.avg_mse,
                "mean_per_gene_pearson": metrics["mean_per_gene_pearson"],
                "median_per_gene_pearson": metrics["median_per_gene_pearson"],
                "mean_per_sample_pearson": metrics["mean_per_sample_pearson"],
                "mean_per_gene_r2": metrics["mean_per_gene_r2"],
                "frac_genes_r_gt_05": metrics["frac_genes_r_gt_05"],
            },
            epoch_results.preds_np,
            epoch_results.targets_np,
        )

    # ── Main train loop ───────────────────────────────────────────────────────

    def __train(self):
        for epoch in range(1, self.epochs + 1):
            t0 = time.time()

            train_stats = self._train_epoch(epoch)
            val_stats, _, _ = self._val_epoch(epoch)

            elapsed = time.time() - t0

            # Monitor metric — fall back to negative val_loss if pearson is 0
            # (happens during model collapse when all predictions are constant)
            val_pearson = val_stats["mean_per_gene_pearson"]
            if val_pearson == 0.0:
                # Use -val_loss so that "higher is better" logic still works
                val_pearson = -val_stats["loss"]

            # TensorBoard
            self.writer.add_scalar("Loss/train", train_stats["loss"], epoch)
            self.writer.add_scalar("Loss/val", val_stats["loss"], epoch)
            self.writer.add_scalar(
                "Pearson/train", train_stats["mean_per_sample_pearson"], epoch
            )
            self.writer.add_scalar("Pearson/val_gene", val_pearson, epoch)
            self.writer.add_scalar(
                "Pearson/val_sample", val_stats["mean_per_sample_pearson"], epoch
            )
            self.writer.add_scalar("R2/val", val_stats["mean_per_gene_r2"], epoch)

            for idx, lr in enumerate(self.scheduler.get_lr()):
                self.writer.add_scalar(f"LR[{idx}]", lr, epoch)

            # History
            self.history["train_loss"].append(train_stats["loss"])
            self.history["val_loss"].append(val_stats["loss"])
            self.history["train_pearson"].append(train_stats["mean_per_sample_pearson"])
            self.history["val_pearson"].append(val_pearson)

            # Checkpoint best
            if val_pearson > self.best_val_pearson:
                self.best_val_pearson = val_pearson
                self.best_epoch = epoch
                self._save_best_checkpoint()

            # Image encoder gradient norm (0.0 = encoder not learning / not active)
            img_grad_norm = 0.0
            if (
                hasattr(self.model, "image_encoder")
                and self.model.image_encoder is not None
            ):
                img_params_with_grad = [
                    p
                    for p in self.model.image_encoder.parameters()
                    if p.grad is not None
                ]
                if img_params_with_grad:
                    img_grad_norm = float(
                        torch.nn.utils.clip_grad_norm_(
                            img_params_with_grad, float("inf")
                        ).item()
                    )
                self.writer.add_scalar("ImageEncoder/grad_norm", img_grad_norm, epoch)

            # Image encoder weight norm (proxy for how much it has moved from init)
            img_weight_norm = 0.0
            if (
                hasattr(self.model, "image_encoder")
                and self.model.image_encoder is not None
            ):
                img_weight_norm = float(
                    sum(
                        p.data.norm(2).item() ** 2
                        for p in self.model.image_encoder.parameters()
                    )
                    ** 0.5
                )
                self.writer.add_scalar(
                    "ImageEncoder/weight_norm", img_weight_norm, epoch
                )

            lr_str = ""
            for idx, lr in enumerate(self.scheduler.get_lr()):
                lr_str += f"lr[{idx}]={lr:.2e} | "

            # Console log
            img_suffix = ""
            if (
                hasattr(self.model, "image_encoder")
                and self.model.image_encoder is not None
            ):
                img_suffix = (
                    f" | img_grad={img_grad_norm:.3f} img_w={img_weight_norm:.1f}"
                )

            print(
                f"Epoch {epoch:03d}/{self.epochs} | "
                f"train_loss={train_stats['loss']:.4f} | "
                f"val_loss={val_stats['loss']:.4f} | "
                f"val_pearson_gene={val_stats['mean_per_gene_pearson']:.4f} | "
                f"val_pearson_sample={val_stats['mean_per_sample_pearson']:.4f} | "
                f"best={self.best_val_pearson:.4f}@{self.best_epoch} | "
                + lr_str
                + f"t={elapsed:.1f}s" + img_suffix
            )

            # Early stopping
            if self.early_stopping(val_pearson, epoch):
                print(
                    f"\nEarly stopping at epoch {epoch} "
                    f"(best was epoch {self.early_stopping.best_epoch})"
                )
                break

    def train(self) -> dict:
        self._orig_sigint_handler = signal.getsignal(signal.SIGINT)
        signal.signal(signal.SIGINT, self._handle_sigint)

        logger.info(f"Starting training for {self.epochs} epochs")
        logger.info(f"Model parameters: {self.model.count_parameters():,}")

        try:
            self.__train()
        except KeyboardInterrupt:
            logger.warning("Training interrupted by Ctrl+C. Saving best checkpoint reached so far.")
            self._save_best_checkpoint()
            raise
        finally:
            self.writer.close()
            if self._orig_sigint_handler is not None:
                signal.signal(signal.SIGINT, self._orig_sigint_handler)

        print(
            f"\nTraining complete. Best val Pearson r = {self.best_val_pearson:.4f} @ epoch {self.best_epoch}"
        )
        return {
            "best_val_pearson": self.best_val_pearson,
            "best_epoch": self.best_epoch,
            "history": self.history,
        }
