"""
3D Contrastive Predictive Coding (CPC) in PyTorch.

Port of the CPC variant in HealthML/self-supervised-3d-tasks
(Taleb et al., "3D Self-Supervised Methods for Medical Imaging", NeurIPS 2020),
which is a Keras implementation. What is kept from the repo:

  * A volume is cut into a patches_per_side^3 grid (default 4x4x4 = 64 patches).
  * One shared patch encoder:  encoder -> flatten -> Linear(code_size).
  * For every "column" (y, z) of the grid, the CONTEXT is a pyramid of the patches
    in the first rows (x = 0 .. n/2-1) around that column (mirrored at the borders),
    ordered row by row, and a GRU turns that sequence into one context vector.
  * Separate Linear heads predict the embeddings of the following patches in the same
    column (x = n/2 .. n-1).
  * It is trained as a binary "real vs. fake" classifier:
        logit = mean over code dims and predicted patches of (prediction * embedding)
    Positive = the true following patches of that column, negative = the following
    patches of a randomly chosen other column (any volume in the batch).
    Loss = binary cross-entropy. (NOT InfoNCE.)
  * Augmentation: random crop (95%) of the volume, zero-padded back; then per patch a
    random flip along the first axis and a random 7/8 crop, zero-padded back.

One implementation difference (mathematically equivalent): the repo materialises every
(context, target) pair as its own copy of the patches and re-encodes them. Here every
patch of the grid is encoded ONCE and the context/target sets are gathered from the
resulting embeddings, which is far cheaper (B*64 encoder passes per step).

What you keep after pretraining is only `cpc.encoder` (embed / GRU / predictors are dropped).
"""

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from utils.trainer import EarlyStopping


# ---------------------------------------------------------------------------
# 1. Which patches form the context / the prediction targets of each column
# ---------------------------------------------------------------------------

def build_cpc_indices(n: int, skip_row: bool = False):
    """
    Port of get_patches_for / get_following_patches from preprocess_grid_3d.

    Patches are indexed flat as x*n*n + y*n + z (same order as crop_patches_3d).
    Columns are indexed c = y*n + z.

    Returns
      ctx_idx:  (n*n, n_terms) int64 -- patches fed to the GRU, in order
      pred_idx: (n*n, n_pred)  int64 -- patches to be predicted
    """
    assert n >= 4, "CPC grid needs patches_per_side >= 4"
    end = n // 2 - 1                                   # last row used as context
    start_pred = end + 2 if skip_row else end + 1      # first row to predict

    def mirror(v):
        if v < 0:
            v = -v
        if v >= n:
            v = 2 * (n - 1) - v
        assert 0 <= v < n
        return v

    def flat(x, y, z):
        return x * n * n + y * n + z

    def row(x, x_start, y0, z0):
        # all patches of row x that lie in the "pyramid" below (x_start, y0, z0)
        out = row(x - 1, x_start, y0, z0) if x > 0 else []
        d = x_start - x
        for y in range(y0 - d, y0 + d + 1):
            for z in range(z0 - d, z0 + d + 1):
                out.append(flat(x, mirror(y), mirror(z)))
        return out

    ctx, pred = [], []
    for y in range(n):
        for z in range(n):
            ctx.append(row(end - 1, end, y, z) + [flat(end, y, z)])
            pred.append([flat(x, y, z) for x in range(start_pred, n)])

    return np.asarray(ctx, dtype=np.int64), np.asarray(pred, dtype=np.int64)


# ---------------------------------------------------------------------------
# 2. Data: volume -> augmented patch grid  (port of preprocess_3d)
# ---------------------------------------------------------------------------

def _random_crop_zero_pad(v: np.ndarray, crop):
    """v: (C, D, H, W). Random crop of size `crop`, zero-padded (centred) back to D,H,W."""
    dims = v.shape[1:]
    starts = [np.random.randint(0, d - c + 1) for d, c in zip(dims, crop)]
    sub = v[(slice(None),) + tuple(slice(s, s + c) for s, c in zip(starts, crop))]
    f1 = [(d - c) // 2 for d, c in zip(dims, crop)]
    f2 = [(d - c) - a for d, c, a in zip(dims, crop, f1)]
    return np.pad(sub, [(0, 0)] + list(zip(f1, f2)), mode="constant", constant_values=0)


def make_patch_grid(volume: np.ndarray, n: int = 4, augment: bool = True,
                    crop_frac: float = 0.95, patch_crop_frac: float = 7.0 / 8.0):
    """
    volume: (C, D, D, D) cube. Returns (n^3, C, g, g, g) with g = D // n.
    """
    c, d, h, w = volume.shape
    assert d == h == w, "volume must be a cube"

    if augment:
        cs = int(d * crop_frac)
        volume = _random_crop_zero_pad(volume, (cs, cs, cs))

    g = d // n
    patches = []
    for i in range(n):
        for j in range(n):
            for k in range(n):
                p = volume[:, i * g:(i + 1) * g, j * g:(j + 1) * g, k * g:(k + 1) * g]
                if augment:
                    if np.random.rand() < 0.5:
                        p = p[:, ::-1]                       # flip first spatial axis
                    pc = int(g * patch_crop_frac)
                    p = _random_crop_zero_pad(p, (pc, pc, pc))
                patches.append(p)
    return np.ascontiguousarray(np.stack(patches))


class CPCVolumeDataset(torch.utils.data.Dataset):
    """Loads (C, D, D, D) .npy volumes and returns their augmented patch grid (n^3, C, g, g, g)."""

    def __init__(self, volume_paths, patches_per_side=4, augment=True):
        self.paths = list(volume_paths)
        self.n = patches_per_side
        self.augment = augment

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, idx):
        v = np.load(self.paths[idx]).astype(np.float32)
        return torch.from_numpy(make_patch_grid(v, self.n, self.augment))


# ---------------------------------------------------------------------------
# 3. The model
# ---------------------------------------------------------------------------

class CPC3D(nn.Module):
    """
    encoder: any nn.Module mapping (N, C, g, g, g) -> (N, feat_dim)   (g = patch edge length)
    """

    def __init__(self, encoder: nn.Module, feat_dim: int, patches_per_side: int = 4,
                 code_size: int = 1024, context_size: int = 256, skip_row: bool = False):
        super().__init__()
        ctx_idx, pred_idx = build_cpc_indices(patches_per_side, skip_row)
        self.register_buffer("ctx_idx", torch.from_numpy(ctx_idx), persistent=False)
        self.register_buffer("pred_idx", torch.from_numpy(pred_idx), persistent=False)
        self.n_cols, self.n_terms = ctx_idx.shape
        self.n_pred = pred_idx.shape[1]

        self.encoder = encoder                                   # <- what you keep
        self.embed = nn.Linear(feat_dim, code_size)              # Flatten + Dense(code_size)
        self.gru = nn.GRU(code_size, context_size, batch_first=True)
        self.predictors = nn.ModuleList(
            [nn.Linear(context_size, code_size) for _ in range(self.n_pred)]
        )

    def forward(self, patches: torch.Tensor):
        """
        patches: (B, n^3, C, g, g, g)  from CPCVolumeDataset.
        Returns (loss, accuracy).
        """
        B, P = patches.shape[:2]

        h = self.encoder(patches.flatten(0, 1))                  # (B*P, feat_dim)
        z = self.embed(h.flatten(1)).view(B, P, -1)              # (B, P, code)

        N = B * self.n_cols
        ctx = z[:, self.ctx_idx].reshape(N, self.n_terms, -1)    # (N, terms, code)
        tgt = z[:, self.pred_idx].reshape(N, self.n_pred, -1)    # (N, n_pred, code)

        _, h_n = self.gru(ctx)
        context = h_n[-1]                                        # (N, context_size)
        preds = torch.stack([p(context) for p in self.predictors], dim=1)  # (N, n_pred, code)

        # negatives: targets of a uniformly chosen *other* column of the batch
        shift = torch.randint(1, N, (N,), device=z.device)
        neg_idx = (torch.arange(N, device=z.device) + shift) % N

        pos_logit = (preds * tgt).mean(-1).mean(-1)              # (N,)
        neg_logit = (preds * tgt[neg_idx]).mean(-1).mean(-1)     # (N,)

        logits = torch.cat([pos_logit, neg_logit])
        labels = torch.cat([torch.ones(N), torch.zeros(N)]).to(z.device)

        loss = F.binary_cross_entropy_with_logits(logits, labels)
        acc = ((logits > 0).float() == labels).float().mean()
        return loss, acc


# ---------------------------------------------------------------------------
# 4. Pretraining loop (same shape as your SimCLR pretrain_encoder)
# ---------------------------------------------------------------------------

def pretrain_cpc(volume_paths, encoder, feat_dim=256, patches_per_side=4,
                 epochs=100, batch_size=4, lr=1e-4, num_workers=4, device="cuda"):
    """
    batch_size is in VOLUMES; each step pushes batch_size * patches_per_side**3 patches
    through the encoder, so keep it small.
    """
    dataset = CPCVolumeDataset(volume_paths, patches_per_side, augment=True)
    loader = torch.utils.data.DataLoader(
        dataset, batch_size=batch_size, shuffle=True,
        num_workers=num_workers, drop_last=True,
    )

    cpc = CPC3D(encoder.to(device), feat_dim, patches_per_side).to(device)
    optimizer = torch.optim.AdamW(cpc.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    cpc.train()
    # encoder = CTImageEncoder(in_channels=2, d_model=256, patch_size=128, dropout=0.15)
    best = 9999.0
    early_stopping = EarlyStopping(patience=50)

    for epoch in range(epochs):
        tot_loss = tot_acc = 0.0
        for patches in loader:
            loss, acc = cpc(patches.to(device))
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
            torch.save(encoder.state_dict(), "./pretrained_models/pretrained_encoder_cpc_idri_64_4_layer.pt")

        if early_stopping(-epoch_loss, epoch):
            print("early stopping")
            break

    return cpc.encoder          # drop embed / GRU / predictors, keep only the encoder



if __name__ == "__main__":
    from pathlib import Path
    from models.image_encoder import CTImageEncoder

    volume_paths = list(Path("data/ssl_ct_idri_64").glob("*.npy"))   # (C, D, D, D) cubes
    # D // patches_per_side is the edge length g of the patches the encoder will see.
    encoder = CTImageEncoder(in_channels=2, d_model=256, patch_size=64, dropout=0.1)
    encoder = pretrain_cpc(volume_paths, encoder, feat_dim=256, epochs=2000)
    # torch.save(encoder.state_dict(), "./pretrained_models/pretrained_encoder_cpc.pt")
