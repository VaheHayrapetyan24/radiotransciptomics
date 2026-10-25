import os
import sys 
# project_path = os.path.abspath(os.path.join('..'))

# if project_path not in sys.path:
#     sys.path.append(project_path)


import pydicom
from pathlib import Path
from pydicom.sr import codes

import highdicom as hd
import xml.etree.ElementTree as ET


from pathlib import Path, PurePath
from utils.dicom_utils import load_dicom_series, load_mask_volume, read_mask_file, resize_volumes_into_patch
import numpy as np

dcmpath = Path("/media/vahe/Samsung SSD980/imaging_project/unlabeled_cts/manifest-1600709154662/LIDC-IDRI")

segpath = Path("/media/vahe/Samsung SSD980/imaging_project/unlabeled_cts/manifest-1585232716547/LIDC-IDRI")



PATCH_SIZE = 64

CACHE_DIR = f"data/ssl_ct_idri_{PATCH_SIZE}"

class Volume:
    def __init__(self, study: str, fold: str):
        self.study = study
        self.dcmpath = dcmpath / study / fold
        self.segpath: Path = segpath / study

        self._find_segs()
        self._load_ct()
        self._load_masks()

        
        


    def _find_segs(self):
        all_segs = [s for s in self.segpath.glob("*Segmentation of Nodule*")]
                
        self.segs = []
    
        for i in range(1, 100):
            seg = next((s for s in all_segs if f"Segmentation of Nodule {i}" in str(s)), None)
            # print(seg, str(s))
            if seg is None:
                break
            self.segs.append(seg / "1-1.dcm")

        assert len(self.segs) > 0, f"Segments not found: {self.segpath}"
        print("=" * 50)
        for s in self.segs:
            print(str(s))

    def _load_ct(self):
        self.volume, self.slices, self.spacing = load_dicom_series(self.dcmpath)
        assert self.volume is not None, f"Failed CT volume: {self.dcmpath}"
        # print("+" * 50)
        # print(self.volume)
        # print(self.slices)
        # print(self.spacing)



    def _load_masks(self):
        self.mask_vs = [self._load_mask(a) for a in self.segs]
        print(len(self.mask_vs))
        self.mask = np.zeros_like(self.mask_vs[0])
        for m in self.mask_vs:
            self.mask += m

        self.mask = np.ceil(self.mask / len(self.mask_vs))


    def _load_mask(self, file: Path) -> np.ndarray | None:
        aligned, _ = load_mask_volume(read_mask_file, file, self.slices, self.dcmpath)
        assert aligned is not None, f"Failed mask: {file}"

        return aligned



def get_patch(volume: Volume, size: int = PATCH_SIZE): 
    if volume.volume is None or volume.mask is None:
        raise ValueError(f"Volume or mask missing for {volume.dcmpath}")

    n_tumor_voxels = int(volume.mask.sum())
    if n_tumor_voxels == 0:
        raise ValueError(f"mask is zeros for {volume.dcmpath}")

    return resize_volumes_into_patch(
        volume_hu=volume.volume,
        mask_volume=volume.mask,
        patch_size=size
    )





lst = []
failed = []

success_n = 0


def extract_and_save(path: Path):
    try:
        vol = Volume(path.parent.relative_to(dcmpath), PurePath(path).name)

        patch = get_patch(vol)

        np.save(f"{CACHE_DIR}/{path.parent.parent.relative_to(dcmpath)}", patch)

        global success_n
        success_n += 1
        print(f"Success {success_n}")
        

    except (AssertionError, ValueError) as e:
        print(f"failed volume: {path} {e}")
        failed.append(path)

def recurse(path: Path):

    dcms = path.glob("*.dcm")
    dcms = [d for d in dcms]
    if len(dcms) > 10:
        print(f"reading {path}")
        extract_and_save(path)
        return

    for p in path.iterdir():
        if p.is_dir():
            recurse(p)

# recurse(dcmpath)

# print(f"Failed count: {len(failed)}")
# print("="*50)
# for f in failed:
#     print(f)


if __name__ == "__main__":
    with open(f"{CACHE_DIR}/failed.txt") as f:
        failed = sorted(f.read().split("\n"))

        print(len(failed))

        for fn in failed:
            print("="*60)
            p = Path(fn)

            sp = Path(CACHE_DIR) / PurePath(p.parent.parent).name

            if sp.exists():
                continue

            extract_and_save(p)

        print("*" * 60)
            




