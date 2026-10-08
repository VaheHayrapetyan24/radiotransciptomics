"""
Self-supervised (SimCLR-style) pretraining for a 3D CNN encoder,
followed by fine-tuning on your small paired (image, RNA-seq) dataset.

STAGE 1: Pretrain the CNN encoder on unlabeled 3D volumes (no RNA-seq needed).
STAGE 2: Attach the pretrained encoder to your transformer decoder and
         fine-tune on your 130 paired samples.

Requirements: torch, torchvision (optional), numpy
"""

import random
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from models.image_encoder import CTImageEncoder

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
# 5. STAGE 1 TRAINING LOOP (pretraining, no RNA-seq / labels used)
# ---------------------------------------------------------------------------

class UnlabeledVolumeDataset(torch.utils.data.Dataset):
    """
    Wrap whatever loading logic you already use for CT/histology volumes.
    This dataset only needs the images -- it can include ALL your TCIA
    volumes, not just the 116-130 that have matched RNA-seq.
    """
    def __init__(self, volume_paths, augment: RandomAugment3D):
        self.paths = volume_paths
        self.augment = augment

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, idx):
        volume = self._load_volume(self.paths[idx])   # -> (C, D, H, W) tensor
        view1 = np.array([volume[0], np.zeros_like(volume[1])])
        view2 = np.array([np.zeros_like(volume[0]), volume[1]])

        # view2 = self.augment(volume)                   # independent augmentation
        return view1, view2

    def _load_volume(self, path):
        return np.load(path)


def pretrain_encoder(
    volume_paths,
    epochs=100,
    batch_size=16,
    lr=3e-4,
    feature_dim=256,
    device="cuda",
):
    augment = RandomAugment3D(crop_size=(64, 64, 64))
    dataset = UnlabeledVolumeDataset(volume_paths, augment)
    loader = torch.utils.data.DataLoader(
        dataset, batch_size=batch_size, shuffle=True,
        num_workers=4, drop_last=True,
    )

    encoder = CTImageEncoder(
        in_channels=2,
        d_model=256,
        patch_size=64,
        dropout=0.15
    ).to(device)
    proj_head = ProjectionHead(in_dim=feature_dim).to(device)

    optimizer = torch.optim.AdamW(
        list(encoder.parameters()) + list(proj_head.parameters()),
        lr=lr, weight_decay=1e-4,
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    encoder.train()
    proj_head.train()
    for epoch in range(epochs):
        total_loss = 0.0
        for view1, view2 in loader:
            view1, view2 = view1.to(device), view2.to(device)

            h1, h2 = encoder(view1), encoder(view2)
            z1, z2 = proj_head(h1), proj_head(h2)

            loss = nt_xent_loss(z1, z2)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total_loss += loss.item()

        scheduler.step()
        print(f"epoch {epoch+1}/{epochs}  loss={total_loss/len(loader):.4f}")

    # Discard proj_head -- keep only the pretrained encoder
    return encoder


# ---------------------------------------------------------------------------
# 6. STAGE 2: FINE-TUNE ON YOUR 130 PAIRED SAMPLES
# ---------------------------------------------------------------------------
# Attach the pretrained encoder to your existing transformer decoder
# (the encoder-decoder architecture you already have) and fine-tune the
# whole thing on the small labeled set. Two common strategies:
#
#   (a) Fine-tune everything, but with a LOWER learning rate on the
#       encoder than on the newly-attached decoder (the encoder is
#       already good, you don't want to destroy it with a big update).
#   (b) Freeze the encoder entirely for the first few epochs (train
#       only the decoder), then unfreeze and fine-tune everything at
#       a low LR ("gradual unfreezing").
#
# Example of (a):

def build_finetune_optimizer(encoder, decoder, encoder_lr=1e-5, decoder_lr=1e-4):
    return torch.optim.AdamW([
        {"params": encoder.parameters(), "lr": encoder_lr},
        {"params": decoder.parameters(), "lr": decoder_lr},
    ], weight_decay=1e-4)


# ---------------------------------------------------------------------------
# Usage sketch:
#
#   volume_paths = [...]  # ALL your CT volumes, paired or not (large set)
#   encoder = pretrain_encoder(volume_paths, epochs=100)
#   torch.save(encoder.state_dict(), "pretrained_encoder.pt")
#
#   # later, in your existing training script:
#   encoder.load_state_dict(torch.load("pretrained_encoder.pt"))
#   optimizer = build_finetune_optimizer(encoder, your_transformer_decoder)
#   # ... continue with your existing PearsonCorrelationLoss training loop
#   # on the 130 paired (image, RNA-seq) samples.
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    ssl_patches_path = "data/ssl_ct_patches"
    volume_paths  = Path(ssl_patches_path).glob( "*.npy")
    volume_paths = [v for v in volume_paths]
    print(volume_paths)

    encoder = pretrain_encoder(volume_paths, epochs=130)
    torch.save(encoder.state_dict(), "./pretrained_models/pretrained_encoder.pt")