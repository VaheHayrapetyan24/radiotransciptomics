from pathlib import Path


class Patient:
    def __init__(self, name: str, series: str | Path, segmentation: str | Path):
        self.name = name
        self.series = series
        self.segmentation = segmentation

    def __repr__(self):
        return f"Patient(name='{self.name}' series='{self.series}', segmentation={self.segmentation})"
    # load series