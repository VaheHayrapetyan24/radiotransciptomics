import numpy as np
from torch import nn
from torch.utils.data import DataLoader

from utils.losses import RadiogenomicsLoss


class EpochResults:
    def __init__(
        self,
        preds_np: np.ndarray,
        targets_np: np.ndarray,
        avg_loss: float,
        avg_mse: float,
        avg_pearson: float,
    ):
        self.preds_np = preds_np
        self.targets_np = targets_np
        self.avg_loss = avg_loss
        self.avg_mse = avg_mse
        self.avg_pearson = avg_pearson


def run_epoch(
    loader: DataLoader,
    model: nn.Module,
    criterion: RadiogenomicsLoss,
    device: str = "cuda",
) -> EpochResults:
    model.eval()

    total_loss = total_mse = total_pearson = 0.0
    all_preds = []
    all_targets = []
    n_batches = len(loader)

    for batch in loader:
        ct = batch["ct_features"].to(device)
        rna = batch["rnaseq"].to(device)
        patch = batch.get("ct_patch")
        if patch is not None:
            patch = patch.to(device)

        out = model(ct_features=ct, ct_patch=patch)
        loss_dict = criterion(out["predictions"], rna)

        total_loss += loss_dict["loss"].item()
        total_mse += loss_dict["mse_loss"].item()
        total_pearson += loss_dict["pearson_loss"].item()

        all_preds.append(out["predictions"].cpu().numpy())
        all_targets.append(rna.cpu().numpy())

    preds_np = np.vstack(all_preds)
    targets_np = np.vstack(all_targets)

    return EpochResults(
        preds_np=preds_np,
        targets_np=targets_np,
        avg_loss=total_loss / n_batches,
        avg_mse=total_mse / n_batches,
        avg_pearson=total_pearson / n_batches,
    )
