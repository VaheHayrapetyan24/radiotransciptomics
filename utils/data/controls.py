"""Imaging-shuffle control (``imaging.shuffle_control``)."""

from __future__ import annotations

import logging
import random

import numpy as np

logger = logging.getLogger(__name__)


def derangement(n: int, seed: int = 0) -> list[int]:
    """Random permutation of range(n) with no fixed point."""
    rng = random.Random(seed)
    perm = list(range(n))
    while any(i == p for i, p in enumerate(perm)):
        rng.shuffle(perm)
    return perm


def shuffle_imaging(data: dict, patch_map: dict | None, imaging_cols: np.ndarray, seed: int = 0):
    """
    Every patient gets another patient's imaging (one random derangement, the same for the
    CT patch, the FMCIB features and every non-clinical feature column). Clinical columns
    and expression stay paired, so whatever the model still gains is the noise floor for
    "CT adds information". Modifies ``data["features"]`` and ``data["fmcib"]`` in place;
    returns the new patch map.
    """
    sample_ids = data["sample_ids"]
    donor_of = derangement(len(sample_ids), seed)
    data["features"][:, imaging_cols] = data["features"][donor_of][:, imaging_cols]
    if data.get("fmcib") is not None:
        data["fmcib"] = data["fmcib"][donor_of]
    if patch_map is not None:
        patch_map = {sample_ids[patient]: patch_map[sample_ids[donor]]
                     for patient, donor in enumerate(donor_of)}
    logger.warning(f"IMAGING SHUFFLE CONTROL: CT patch / FMCIB features + {len(imaging_cols)} "
                   f"imaging feature columns deranged across {len(sample_ids)} patients")
    return patch_map
