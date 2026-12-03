"""
3D rotation prediction in PyTorch.

Port of the 3D rotation algorithm in HealthML/self-supervised-3d-tasks
(Taleb et al., "3D Self-Supervised Methods for Medical Imaging", NeurIPS 2020;
original idea: Gidaris et al., 2018), which is a Keras implementation.

Pretext task (as in the repo):
  * The WHOLE volume is rotated by one of 10 orientations chosen uniformly at random:
        0        identity
        1, 2, 3  90 / 180 / 270 degrees in the plane of the 1st and 2nd spatial axes (about the 3rd; "Z" in the repo)
        4, 5, 6  90 / 180 / 270 degrees in the plane of the 2nd and 3rd spatial axes (about the 1st; "X")
        7, 8, 9  90 / 180 / 270 degrees in the plane of the 1st and 3rd spatial axes (about the 2nd; "Y")
    (the transforms are copied one-to-one from rotate_batch_3d, so the 10 classes are the same).
  * The encoder embeds the rotated volume; a classifier head predicts which of the 10
    rotations was applied (10-way softmax / cross-entropy). No other augmentation.
  * All channels (CT and mask) are rotated together.

Head (repo's "big_fully", then the classification layer):
    Linear(feat, 2048) -> ReLU -> BatchNorm -> Dropout(0.5)
    Linear(2048, 1024) -> ReLU -> BatchNorm -> Dropout(0.5)
    Linear(1024, 10)

After pretraining keep only `rot.encoder`; the head is thrown away.

    uv run python -m scripts.ssl_pretraining.rotation [--data-dir ...] [--save-path ...]
"""

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from utils.training.ssl_pretraining import (make_loader, pretrain, split_paths, ssl_arg_parser,
                                            volume_paths)


# ---------------------------------------------------------------------------
# 1. The 10 rotations  (port of rotate_batch_3d)
# ---------------------------------------------------------------------------
# The repo stores volumes as (x, y, z, C); here volumes are (C, x, y, z), so every axis
# index of the repo is shifted by one and the channel axis is left alone.

N_ROTATIONS = 10


def rotate_volume(v: np.ndarray, rot: int) -> np.ndarray:
    """v: (C, D, D, D) cube. rot in [0, 9]. Returns the rotated copy, same shape."""
    if rot == 0:
        out = v
    elif rot == 1:
        out = np.transpose(np.flip(v, 2), (0, 2, 1, 3))         # 90 deg about the 3rd axis
    elif rot == 2:
        out = np.flip(v, (1, 2))                                # 180 deg
    elif rot == 3:
        out = np.flip(np.transpose(v, (0, 2, 1, 3)), 2)         # 270 deg
    elif rot == 4:
        out = np.transpose(np.flip(v, 2), (0, 1, 3, 2))         # 90 deg about the 1st axis
    elif rot == 5:
        out = np.flip(v, (2, 3))                                # 180 deg
    elif rot == 6:
        out = np.flip(np.transpose(v, (0, 1, 3, 2)), 2)         # 270 deg
    elif rot == 7:
        out = np.transpose(np.flip(v, 1), (0, 3, 2, 1))         # 90 deg about the 2nd axis
    elif rot == 8:
        out = np.flip(v, (1, 3))                                # 180 deg
    elif rot == 9:
        out = np.flip(np.transpose(v, (0, 3, 2, 1)), 1)         # 270 deg
    else:
        raise ValueError(rot)
    return np.ascontiguousarray(out)


class RotationVolumeDataset(torch.utils.data.Dataset):
    """Loads (C, D, D, D) .npy volumes; returns (randomly rotated volume, rotation label)."""

    def __init__(self, volume_paths):
        self.paths = list(volume_paths)

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, idx):
        v = np.load(self.paths[idx]).astype(np.float32)
        assert v.ndim == 4 and v.shape[1] == v.shape[2] == v.shape[3], "volume must be (C, D, D, D)"
        rot = np.random.randint(N_ROTATIONS)
        return torch.from_numpy(rotate_volume(v, rot)), torch.tensor(rot, dtype=torch.long)


class AllRotationsDataset(torch.utils.data.Dataset):
    """Deterministic hold-out set: every volume under each of the 10 rotations."""

    def __init__(self, volume_paths):
        self.paths = list(volume_paths)

    def __len__(self):
        return len(self.paths) * N_ROTATIONS

    def __getitem__(self, idx):
        path_idx, rot = divmod(idx, N_ROTATIONS)
        v = np.load(self.paths[path_idx]).astype(np.float32)
        return torch.from_numpy(rotate_volume(v, rot)), torch.tensor(rot, dtype=torch.long)


# ---------------------------------------------------------------------------
# 2. The model
# ---------------------------------------------------------------------------

class Rotation3D(nn.Module):
    """
    encoder: any nn.Module mapping (N, C, D, D, D) -> (N, feat_dim)
    """

    def __init__(self, encoder: nn.Module, feat_dim: int, dropout: float = 0.5):
        super().__init__()
        self.encoder = encoder                                    # <- what you keep
        self.head = nn.Sequential(                                # big_fully + classifier
            nn.Linear(feat_dim, 2048), nn.ReLU(inplace=True),
            nn.BatchNorm1d(2048), nn.Dropout(dropout),
            nn.Linear(2048, 1024), nn.ReLU(inplace=True),
            nn.BatchNorm1d(1024), nn.Dropout(dropout),
            nn.Linear(1024, N_ROTATIONS),
        )

    def forward(self, x: torch.Tensor, labels: torch.Tensor):
        """x: (B, C, D, D, D), labels: (B,) long.  Returns (loss, accuracy)."""
        logits = self.head(self.encoder(x).flatten(1))
        loss = F.cross_entropy(logits, labels)
        acc = (logits.argmax(1) == labels).float().mean()
        return loss, acc


# ---------------------------------------------------------------------------
# 3. Pretraining
# ---------------------------------------------------------------------------

def pretrain_rotation(paths, encoder, save_path, feat_dim=256, epochs=100, batch_size=16,
                      lr=1e-4, patience=70, num_workers=4, device="cuda", holdout_paths=(), monitor="train"):
    loader = make_loader(RotationVolumeDataset(paths), batch_size, num_workers)
    val_loader = (make_loader(AllRotationsDataset(holdout_paths), batch_size, num_workers,
                              train=False) if holdout_paths else None)
    # chance level: loss ln(10) = 2.303, accuracy 0.10
    return pretrain(Rotation3D(encoder, feat_dim), loader, epochs, save_path,
                    lr=lr, patience=patience, device=device, val_loader=val_loader,
                    monitor=monitor)


if __name__ == "__main__":
    import logging
    from models.image_encoder import CTImageEncoder

    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(message)s")
    args = ssl_arg_parser("3D rotation pretraining",
                          "pretrained_models/pretrained_encoder_rot_idri_64_4_layer.pt",
                          patience=70).parse_args()
    from utils.config import set_seed
    set_seed(args.seed)
    train_paths, holdout_paths = split_paths(volume_paths(args.data_dir), args.holdout_frac,
                                             args.seed)
    logging.info(f"Volumes: {len(train_paths)} train / {len(holdout_paths)} hold-out")
    encoder = CTImageEncoder(in_channels=2, d_model=256, dropout=0.1)
    pretrain_rotation(train_paths, encoder, args.save_path, epochs=args.epochs,
                      batch_size=args.batch_size, lr=args.lr, patience=args.patience,
                      num_workers=args.num_workers, device=args.device,
                      holdout_paths=holdout_paths, monitor=args.monitor)
