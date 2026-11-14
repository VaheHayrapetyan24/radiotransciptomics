from __future__ import annotations

from pathlib import Path


class Patient:
    """A patient of an unlabeled CT collection: its CT series folder and its segmentation folder."""

    def __init__(self, name: str, series: str | Path, segmentation: str | Path):
        self.name = name
        self.series = series
        self.segmentation = segmentation

    def __repr__(self):
        return f"Patient(name='{self.name}' series='{self.series}', segmentation={self.segmentation})"
