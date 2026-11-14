from __future__ import annotations

import math


class EarlyStopping:
    """Stops after ``patience`` calls without an improvement larger than ``min_delta``.
    NaN scores never count as an improvement. ``best_epoch`` is the epoch of the
    last improvement, so callers can checkpoint when ``best_epoch == epoch``."""

    def __init__(self, patience: int = 20, mode: str = "max", min_delta: float = 1e-5):
        if mode not in ("max", "min"):
            raise ValueError("mode must be 'max' or 'min'")
        self.patience = patience
        self.mode = mode
        self.min_delta = min_delta
        self.best_score = -math.inf if mode == "max" else math.inf
        self.counter = 0
        self.best_epoch = -1

    def __call__(self, score: float, epoch: int) -> bool:
        if self.mode == "max":
            improved = score > self.best_score + self.min_delta
        else:
            improved = score < self.best_score - self.min_delta
        if improved:
            self.best_score = score
            self.best_epoch = epoch
            self.counter = 0
            return False
        self.counter += 1
        return self.counter >= self.patience
