"""
3D Relative Patch Location (RPL) in PyTorch.

Port of the RPL algorithm in HealthML/self-supervised-3d-tasks
(Taleb et al., "3D Self-Supervised Methods for Medical Imaging", NeurIPS 2020;
original idea: Doersch et al., 2015), which is a Keras implementation.

Pretext task (as in the repo):
  * A volume is cut into a patches_per_side^3 grid (default 3x3x3 = 27 cells).
  * The centre cell is always one input patch. A second patch is taken from one of the
    other 26 cells, chosen uniformly at random. The label is WHICH of the 26 cells it was.
  * Both patches go through the SAME encoder, their features are concatenated and a
    classifier head predicts the cell (26-way softmax / cross-entropy).
  * "patch_jitter": every patch is smaller than its grid cell (cell edge - jitter) and is
    cut from a random position inside the cell. This leaves a random gap between the two
    patches, so the task cannot be solved by matching the patch borders.
  * No other augmentation (same as the repo).

Head (repo's "big_fully", then the classification layer):
    Linear(2*feat, 2048) -> ReLU -> BatchNorm -> Dropout(0.5)
    Linear(2048, 1024)   -> ReLU -> BatchNorm -> Dropout(0.5)
    Linear(1024, 26)

After pretraining keep only `rpl.encoder`; the head is thrown away.
"""

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from utils.trainer import EarlyStopping


# ---------------------------------------------------------------------------
# 1. Data: volume -> (centre patch, other patch), label   (port of preprocess_batch_3d)
# ---------------------------------------------------------------------------


def make_rpl_sample(
    volume: np.ndarray, n: int = 3, jitter: int = 3, train: bool = True
):
    """
    volume: (C, D, D, D) cube.
    Returns
      patches: (2, C, p, p, p) float -- [centre patch, other patch], p = D // n - jitter
      label:   int in [0, n^3 - 2]   -- index of the other patch among the n^3 - 1 non-centre cells
    """
    c, d, h, w = volume.shape
    assert d == h == w, "volume must be a cube"
    assert n % 2 == 1, "RPL needs an odd grid so that there is a centre cell"

    g = d // n  # edge of one grid cell
    p = g - jitter  # edge of one patch
    assert p > 0
    n_cells = n**3
    center = n_cells // 2  # flat index of the centre cell (x*n*n + y*n + z)

    label = np.random.randint(n_cells - 1)
    other = label + 1 if label >= center else label  # skip the centre cell

    def get(idx):
        i, rem = divmod(idx, n * n)
        j, k = divmod(rem, n)
        cell = volume[:, i * g : (i + 1) * g, j * g : (j + 1) * g, k * g : (k + 1) * g]
        if train:  # random position inside the cell (centre position at test time)
            o = [np.random.randint(0, g - p + 1) for _ in range(3)]
        else:
            o = [(g - p) // 2] * 3
        return cell[:, o[0] : o[0] + p, o[1] : o[1] + p, o[2] : o[2] + p]

    patches = np.stack([get(center), get(other)])
    return np.ascontiguousarray(patches), label


class RPLVolumeDataset(torch.utils.data.Dataset):
    """Loads (C, D, D, D) .npy volumes; returns ((2, C, p, p, p) patches, label)."""

    def __init__(self, volume_paths, patches_per_side=3, patch_jitter=3, train=True):
        self.paths = list(volume_paths)
        self.n = patches_per_side
        self.jitter = patch_jitter
        self.train = train

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, idx):
        v = np.load(self.paths[idx]).astype(np.float32)
        patches, label = make_rpl_sample(v, self.n, self.jitter, self.train)
        return torch.from_numpy(patches), torch.tensor(label, dtype=torch.long)


# ---------------------------------------------------------------------------
# 2. The model
# ---------------------------------------------------------------------------


class RPL3D(nn.Module):
    """
    encoder: any nn.Module mapping (N, C, p, p, p) -> (N, feat_dim)
    """

    def __init__(
        self,
        encoder: nn.Module,
        feat_dim: int,
        patches_per_side: int = 3,
        dropout: float = 0.5,
    ):
        super().__init__()
        n_classes = patches_per_side**3 - 1
        self.encoder = encoder  # <- what you keep
        self.head = nn.Sequential(  # big_fully + classifier
            nn.Linear(2 * feat_dim, 2048),
            nn.ReLU(inplace=True),
            nn.BatchNorm1d(2048),
            nn.Dropout(dropout),
            nn.Linear(2048, 1024),
            nn.ReLU(inplace=True),
            nn.BatchNorm1d(1024),
            nn.Dropout(dropout),
            nn.Linear(1024, n_classes),
        )

    def forward(self, patches: torch.Tensor, labels: torch.Tensor):
        """
        patches: (B, 2, C, p, p, p), labels: (B,) long.  Returns (loss, accuracy).
        """
        B = patches.shape[0]
        h = self.encoder(patches.flatten(0, 1))  # (2B, feat_dim), shared weights
        h = h.flatten(1).reshape(B, -1)  # [centre feats | other feats]
        logits = self.head(h)
        loss = F.cross_entropy(logits, labels)
        acc = (logits.argmax(1) == labels).float().mean()
        return loss, acc


# ---------------------------------------------------------------------------
# 3. Pretraining loop (same shape as your SimCLR / CPC loops)
# ---------------------------------------------------------------------------


def pretrain_rpl(
    volume_paths,
    encoder,
    feat_dim=256,
    patches_per_side=3,
    patch_jitter=3,
    epochs=100,
    batch_size=32,
    lr=1e-4,
    num_workers=4,
    device="cuda",
):
    dataset = RPLVolumeDataset(volume_paths, patches_per_side, patch_jitter, train=True)
    loader = torch.utils.data.DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        drop_last=True,
    )

    rpl = RPL3D(encoder.to(device), feat_dim, patches_per_side).to(device)
    optimizer = torch.optim.AdamW(rpl.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    rpl.train()
    best = 9999.0
    early_stopping = EarlyStopping(patience=50)

    for epoch in range(epochs):
        tot_loss = tot_acc = 0.0
        for patches, labels in loader:
            loss, acc = rpl(patches.to(device), labels.to(device))
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            tot_loss += loss.item()
            tot_acc += acc.item()
        scheduler.step()
        epoch_loss = tot_loss / len(loader)
        epoch_acc = tot_acc / len(loader)
        print(
            f"epoch {epoch + 1}/{epochs}  loss={epoch_loss:.4f}  "
            f"acc={epoch_acc:.3f}"
        )

        if epoch_loss < best:
            best = epoch_loss
            torch.save(encoder.state_dict(), "./pretrained_models/pretrained_encoder_rpl_idri_64_4_layer.pt")

        if early_stopping(-epoch_loss, epoch):
            print("early stopping")
            break

    return rpl.encoder  # drop the head, keep only the encoder


# ---------------------------------------------------------------------------
# Usage:
#
#   from pathlib import Path
#   from models.image_encoder import CTImageEncoder
#
#   volume_paths = list(Path("data/ssl_ct_patches").glob("*.npy"))   # (C, D, D, D) cubes
#   # patch edge p = D // patches_per_side - patch_jitter  (64 -> 21 - 3 = 18 for the defaults)
#   encoder = CTImageEncoder(in_channels=2, d_model=256, patch_size=p, dropout=0.15)
#   encoder = pretrain_rpl(volume_paths, encoder, feat_dim=256, epochs=130)
#   torch.save(encoder.state_dict(), "./pretrained_models/pretrained_encoder_rpl.pt")
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    from pathlib import Path
    from models.image_encoder import CTImageEncoder

    volume_paths = list(Path("data/ssl_ct_idri_64").glob("*.npy"))  # (C, D, D, D) cubes
    # D // patches_per_side is the edge length g of the patches the encoder will see.
    encoder = CTImageEncoder(in_channels=2, d_model=256, patch_size=64, dropout=0.1)
    encoder = pretrain_rpl(volume_paths, encoder, feat_dim=256, epochs=2000)
    # torch.save(encoder.state_dict(), "./pretrained_models/pretrained_encoder_cpc.pt")
