"""
64³ CT + mask patches of the LIDC-IDRI collection for self-supervised encoder pretraining
(the default --data-dir of scripts/ssl_pretraining/*). The mask of a scan is the union of
its "Segmentation of Nodule i" DICOM-SEG files.

    uv run python -m scripts.preprocessing.precompute_ssl_lidc_patches                  # all scans
    uv run python -m scripts.preprocessing.precompute_ssl_lidc_patches --retry-failed   # scans in failed.txt
"""

from __future__ import annotations

import argparse
from pathlib import Path, PurePath

import numpy as np

from utils.imaging.dicom_io import load_dicom_series, load_mask_volume, read_mask_file
from utils.imaging.patches import resize_volumes_into_patch

DICOM_DIR = Path("/media/vahe/Samsung SSD980/imaging_project/unlabeled_cts/manifest-1600709154662/LIDC-IDRI")
SEGMENTATION_DIR = Path("/media/vahe/Samsung SSD980/imaging_project/unlabeled_cts/manifest-1585232716547/LIDC-IDRI")
PATCH_SIZE = 64
CACHE_DIR = Path(f"data/ssl_ct_idri_{PATCH_SIZE}")
MIN_SLICES = 10   # a folder with more .dcm files than this is a CT series


class Volume:
    """One LIDC-IDRI CT series and the union of its nodule segmentations."""

    def __init__(self, study: str | Path, series_folder: str):
        self.dcmpath = DICOM_DIR / study / series_folder
        self.segpath = SEGMENTATION_DIR / study
        self.segmentation_files = self._find_segmentations()
        self.volume, self.slices, self.spacing = load_dicom_series(self.dcmpath)
        assert self.volume is not None, f"Failed CT volume: {self.dcmpath}"
        self.mask = self._union_mask()

    def _find_segmentations(self) -> list[Path]:
        candidates = list(self.segpath.glob("*Segmentation of Nodule*"))
        files = []
        for nodule in range(1, 100):
            folder = next((c for c in candidates if f"Segmentation of Nodule {nodule}" in str(c)), None)
            if folder is None:
                break
            files.append(folder / "1-1.dcm")
        assert files, f"Segments not found: {self.segpath}"
        print("=" * 50)
        for file in files:
            print(str(file))
        return files

    def _union_mask(self) -> np.ndarray:
        masks = []
        for file in self.segmentation_files:
            aligned, _ = load_mask_volume(read_mask_file, file, self.slices, self.dcmpath)
            assert aligned is not None, f"Failed mask: {file}"
            masks.append(aligned)
        print(len(masks))
        mask_sum = np.zeros_like(masks[0])
        for mask in masks:
            mask_sum += mask
        return np.ceil(mask_sum / len(masks))


def get_patch(volume: Volume, size: int = PATCH_SIZE) -> np.ndarray:
    if volume.volume is None or volume.mask is None:
        raise ValueError(f"Volume or mask missing for {volume.dcmpath}")
    if int(volume.mask.sum()) == 0:
        raise ValueError(f"mask is zeros for {volume.dcmpath}")
    return resize_volumes_into_patch(volume_hu=volume.volume, mask_volume=volume.mask, patch_size=size)


def extract_and_save(series_dir: Path, failed: list[Path]) -> bool:
    try:
        volume = Volume(series_dir.parent.relative_to(DICOM_DIR), PurePath(series_dir).name)
        np.save(CACHE_DIR / series_dir.parent.parent.relative_to(DICOM_DIR), get_patch(volume))
        return True
    except (AssertionError, ValueError) as e:
        print(f"failed volume: {series_dir} {e}")
        failed.append(series_dir)
        return False


def crawl(folder: Path, failed: list[Path]) -> int:
    """Extract every CT series below ``folder``; returns the number saved."""
    if len(list(folder.glob("*.dcm"))) > MIN_SLICES:
        print(f"reading {folder}")
        return int(extract_and_save(folder, failed))
    return sum(crawl(child, failed) for child in folder.iterdir() if child.is_dir())


def main():
    parser = argparse.ArgumentParser(description="LIDC-IDRI patches for SSL pretraining")
    parser.add_argument("--retry-failed", action="store_true",
                        help=f"Only the series listed in {CACHE_DIR}/failed.txt")
    args = parser.parse_args()
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    failed: list[Path] = []

    if args.retry_failed:
        series_dirs = sorted(Path(line) for line in (CACHE_DIR / "failed.txt").read_text().split("\n") if line)
        print(len(series_dirs))
        for series_dir in series_dirs:
            print("=" * 60)
            if (CACHE_DIR / f"{PurePath(series_dir.parent.parent).name}.npy").exists():
                continue
            extract_and_save(series_dir, failed)
        print("*" * 60)
    else:
        n_saved = crawl(DICOM_DIR, failed)
        print(f"Saved {n_saved} patches | failed: {len(failed)}")
        (CACHE_DIR / "failed.txt").write_text("\n".join(str(path) for path in failed))


if __name__ == "__main__":
    main()
