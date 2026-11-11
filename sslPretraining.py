"""
Self-supervised (SimCLR-style) pretraining for a 3D CNN encoder,
followed by fine-tuning on your small paired (image, RNA-seq) dataset.

STAGE 1: Pretrain the CNN encoder on unlabeled 3D volumes (no RNA-seq needed).
STAGE 2: Attach the pretrained encoder to your transformer decoder and
         fine-tune on your 130 paired samples.

Requirements: torch, torchvision (optional), numpy
"""

import random

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from models.image_encoder import CTImageEncoder
from utils.ssl_common import make_loader, pretrain, ssl_arg_parser, volume_paths

# ---------------------------------------------------------------------------
# 1. AUGMENTATIONS FOR 3D VOLUMES
# ---------------------------------------------------------------------------
# SimCLR's quality depends heavily on the augmentations being strong enough
# that the two views are genuinely different, but not so destructive that
# no shared signal remains. For CT volumes, reasonable choices are:
#   - random 3D crop (different sub-volume each time)
#   - random flip along each axis
#   - random small rotation
#   - intensity jitter (brightness/contrast-style scaling, since CT has
#     Hounsfield units rather than RGB)
#   - random Gaussian noise
# Implement these with whatever 3D augmentation library you already use
# (torchio is a good option for medical volumes). Below is a minimal
# from-scratch version to show the structure.

 # The augment will flip/crop both of the slices and mask volumes, 
 # but will only introduce noise on the slices volume
class RandomAugment3D:
    def __init__(self, crop_size=(64, 64, 64), noise_std=0.02):
        self.crop_size = crop_size
        self.noise_std = noise_std

    def __call__(self, volume: np.ndarray) -> np.ndarray:
        # volume: (C, D, H, W), channel 0 = CT, channel 1 = mask
        v = self._random_crop(volume)
        v = self._random_flip(v)
        v = self._intensity_jitter(v)
        noise = np.random.randn(*v[0].shape).astype(v.dtype) * self.noise_std
        v[0] += noise
        return v

    def _random_crop(self, v):
        c, d, h, w = v.shape
        cd, ch, cw = self.crop_size
        d0 = random.randint(0, max(d - cd, 0))
        h0 = random.randint(0, max(h - ch, 0))
        w0 = random.randint(0, max(w - cw, 0))
        # .copy() so the in-place edits below don't modify the original volume
        return v[:, d0:d0 + cd, h0:h0 + ch, w0:w0 + cw].copy()

    def _random_flip(self, v):
        for axis in [1, 2, 3]:  # axes of the full (C, D, H, W) array
            if random.random() < 0.5:
                v = np.flip(v, axis=axis)  # flips CT and mask together
        return np.ascontiguousarray(v)

    def _intensity_jitter(self, v):
        scale = 1.0 + (random.random() - 0.5) * 0.2  # +/-10%
        shift = (random.random() - 0.5) * 0.1
        v[0] = v[0] * scale + shift
        return v


# ---------------------------------------------------------------------------
# 3. THE PROJECTION HEAD
# ---------------------------------------------------------------------------
# SimCLR trains the contrastive loss on top of a small extra MLP ("projection
# head"), not directly on the encoder's output. Empirically, features taken
# from BEFORE this head (i.e. straight from the encoder) transfer better to
# downstream tasks, which is exactly what we want -- so after pretraining we
# discard the projection head and keep only the encoder.

class ProjectionHead(nn.Module):
    def __init__(self, in_dim=256, hidden_dim=256, out_dim=128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, out_dim),
        )

    def forward(self, x):
        return F.normalize(self.net(x), dim=1)


# ---------------------------------------------------------------------------
# 4. THE CONTRASTIVE (NT-Xent / InfoNCE) LOSS
# ---------------------------------------------------------------------------
# For a batch of N volumes, we get 2N views (2 per volume) after augmentation.
# For each view, its positive pair is the OTHER view of the same volume;
# every other view in the batch (2N - 2 of them) is treated as a negative.

def nt_xent_loss(z1: torch.Tensor, z2: torch.Tensor, temperature: float = 0.5):
    """
    z1, z2: (N, D) projected & L2-normalized embeddings of the two views.
    """
    N = z1.size(0)
    z = torch.cat([z1, z2], dim=0)                      # (2N, D)
    sim = torch.mm(z, z.t()) / temperature               # (2N, 2N) cosine sims

    # mask out self-similarity
    mask = torch.eye(2 * N, device=z.device, dtype=torch.bool)
    sim.masked_fill_(mask, -1e9)

    # positive pair indices: for row i, its positive is i+N (mod 2N)
    targets = torch.cat([
        torch.arange(N, 2 * N, device=z.device),
        torch.arange(0, N, device=z.device),
    ])

    return F.cross_entropy(sim, targets)


# ---------------------------------------------------------------------------
# 5. STAGE 1: pretraining on unlabeled volumes (no RNA-seq needed)
# ---------------------------------------------------------------------------

class UnlabeledVolumeDataset(torch.utils.data.Dataset):
    """Returns two independently augmented views of the same 2-channel (CT + mask) volume.
    Can include ALL CT volumes, not just the ones with matched RNA-seq."""

    def __init__(self, volume_paths, augment: RandomAugment3D):
        self.paths = list(volume_paths)
        self.augment = augment

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, idx):
        volume = np.load(self.paths[idx]).astype(np.float32)   # (C, D, H, W)
        return (torch.from_numpy(self.augment(volume)),
                torch.from_numpy(self.augment(volume)))


class SimCLR3D(nn.Module):
    """Encoder + projection head trained with NT-Xent; keep only ``encoder`` afterwards."""

    def __init__(self, encoder: nn.Module, feature_dim: int = 256, temperature: float = 0.5):
        super().__init__()
        self.encoder = encoder
        self.proj_head = ProjectionHead(in_dim=feature_dim)
        self.temperature = temperature

    def forward(self, view1: torch.Tensor, view2: torch.Tensor):
        z1 = self.proj_head(self.encoder(view1))
        z2 = self.proj_head(self.encoder(view2))
        return nt_xent_loss(z1, z2, self.temperature), None


def pretrain_encoder(paths, save_path, epochs=100, batch_size=16, lr=3e-4, feature_dim=256,
                     crop_size=64, patience=50, num_workers=4, device="cuda"):
    dataset = UnlabeledVolumeDataset(paths, RandomAugment3D(crop_size=(crop_size,) * 3))
    loader = make_loader(dataset, batch_size, num_workers)
    encoder = CTImageEncoder(in_channels=2, d_model=feature_dim, patch_size=crop_size, dropout=0.15)
    return pretrain(SimCLR3D(encoder, feature_dim), loader, epochs, save_path,
                    lr=lr, patience=patience, device=device)


# ---------------------------------------------------------------------------
# 6. STAGE 2: fine-tuning on the paired samples
# ---------------------------------------------------------------------------
# Point imaging.pretrained_encoder in configs/config.yaml at the saved weights and
# run train.py. training.freeze_image_encoder keeps the encoder fixed; set it to
# false to fine-tune it with training.image_encoder_learning_rate.


if __name__ == "__main__":
    import logging

    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(message)s")
    args = ssl_arg_parser("SimCLR-style 3D pretraining", "pretrained_models/pretrained_encoder.pt",
                          data_dir="data/ssl_ct_patches", epochs=130, lr=3e-4).parse_args()
    pretrain_encoder(volume_paths(args.data_dir), args.save_path, epochs=args.epochs,
                     batch_size=args.batch_size, lr=args.lr, patience=args.patience,
                     num_workers=args.num_workers, device=args.device)
