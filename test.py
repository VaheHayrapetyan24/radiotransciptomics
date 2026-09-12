# import os
# import numpy as np
# import pydicom

# dicom_dir = "/media/vahe/Samsung SSD980/imaging_project/manifest-1622561851074/NSCLC Radiogenomics/R01-001/09-06-1990-NA-CT CHEST ABD PELVIS WITH CON-98785/1000.000000-3D Slicer segmentation result-67652"
# files = [os.path.join(dicom_dir, f) for f in os.listdir(dicom_dir)]
# files = [f for f in files if f.lower().endswith(".dcm")]

# print(f"Found {len(files)} DICOM files in {dicom_dir}")

# # Read and sort by SliceLocation (or InstanceNumber as fallback)
# datasets = [pydicom.dcmread(f) for f in files]

# print(datasets[0])  # Print the first dataset to check its contents
# # datasets = [d for d in datasets if hasattr(d, "SliceLocation")]
# # datasets.sort(key=lambda d: d.SliceLocation)

# # Build 3D volume: (z, y, x) or (y, x, z) depending on preference
# volume = np.stack([d.pixel_array for d in datasets], axis=0)
# print(volume.shape)  # e.g. (num_slices, height, width)

import matplotlib
import pandas as pd
import pydicom
import yaml
from collections.abc import Iterator
from radiomics.firstorder import RadiomicsFirstOrder
from radiomics.glcm import RadiomicsGLCM
from radiomics.glrlm import RadiomicsGLRLM
from radiomics.glszm import RadiomicsGLSZM
from radiomics.ngtdm import RadiomicsNGTDM
from radiomics.shape import RadiomicsShape
# from radiomics import (
#     # RadiomicsFirstOrder,
#     RadiomicsGLCM,
#     RadiomicsGLRLM,
#     RadiomicsGLSZM,
#     RadiomicsNGTDM,
#     RadiomicsShape,
# )

from radiomics_extraction import extract_radiomics_features, numpy_to_sitk
from utils.dicom_utils import (
    Spacing,
    build_aim_coord_map,
    get_volume_and_mask_full_aligned,
)

matplotlib.use("TkAgg")
import matplotlib.pyplot as plt
import numpy as np

patient_ids = [
    "R01-023", 
    # "R01-004"
]

dcm_paths = [
    # "/media/vahe/Samsung SSD980/imaging_project/manifest-1622561851074/NSCLC Radiogenomics/R01-001/09-06-1990-NA-CT CHEST ABD PELVIS WITH CON-98785/1000.000000-3D Slicer segmentation result-67652/1-1.dcm",
    # "/media/vahe/Samsung SSD980/imaging_project/manifest-1622561851074/NSCLC Radiogenomics/R01-002/09-20-1990-NA-CT THORAX-55296/1000.000000-3D Slicer segmentation result-74062/1-1.dcm",
    "/media/vahe/Samsung SSD980/imaging_project/manifest-1622561851074/NSCLC Radiogenomics/R01-146/08-28-1996-NA-CT Chest Reference Only-27444/1000.000000-ePAD Generated DSO Dec-22-1434-03566/1-1.dcm"
]

def show_mask():
    for dcm_path in dcm_paths:
        ds = pydicom.dcmread(dcm_path)

        # print(ds.dir())
        vol = ds.pixel_array

        print(f"Unique values in volume: {np.unique(vol)}, shape: {vol.shape} for {dcm_path} \n\n")


        # def normalize_slice(img):
        #     img = img.astype(np.float32)
        #     mn, mx = img.min(), img.max()
        #     if mx > mn:
        #         img = (img - mn) / (mx - mn)
        #     return img

        plt.ion()
        fig, ax = plt.subplots()

        img = ax.imshow(vol[0], cmap="gray", vmin=0, vmax=1)
        ax.set_title("z = 0")
        ax.axis("off")

        for z in range(vol.shape[0] - 1, 0, -1):
            img.set_data(vol[z])
            ax.set_title(f"z = {z}")
            fig.canvas.draw_idle()
            plt.pause(0.08)


        plt.ioff()
        plt.show()



def get_volumes_of_patients(patient_ids: list[str]) -> list[tuple[np.ndarray, np.ndarray, Spacing]]:
    with open("configs/config.yaml") as f:
        cfg = yaml.safe_load(f)

    icfg = cfg.get("imaging", {})

    dicom_root = icfg.get("dicom_root", "")
    coords_csv = "data/aim_nodule_coords.csv"


    coord_map = build_aim_coord_map(coords_csv)

    # print(f"typeof coord_map: {type(coord_map)}")

    # print(f"Loaded {len(coord_map)} patient coordinates from {coords_csv}")

    results = [get_volume_and_mask_full_aligned(patient_id, dicom_root, coord_map) for patient_id in patient_ids]


    return results


def show_aligned_both():
    volume_hu, mask, spacing = get_volumes_of_patients(["R01-023"])[0]

    plt.ion()
    fig, (ax_vol, ax_mask) = plt.subplots(1, 2, figsize=(12, 6))

    img = ax_vol.imshow(volume_hu[0], cmap="gray", vmin=0, vmax=1)
    ax_vol.set_title("Volume z = 0")
    ax_vol.axis("off")

    mask_img = ax_mask.imshow(mask[0], cmap="gray", vmin=0, vmax=1)
    ax_mask.set_title("Mask z = 0")
    ax_mask.axis("off")

    # Animate slices in sync (include z=0)
    for z in range(volume_hu.shape[0] - 1, -1, -1):
        img.set_data(volume_hu[z])
        ax_vol.set_title(f"Volume z = {z}")

        # Update mask (ensure same indexing)
        if z < mask.shape[0]:
            mask_img.set_data(mask[z])
            ax_mask.set_title(f"Mask z = {z}")

        fig.canvas.draw_idle()
        plt.pause(0.01)

    plt.ioff()
    plt.show()

def get_all_feature_map(volume_hu: np.ndarray, mask: np.ndarray, spacing: Spacing) -> Iterator[tuple[str, pd.DataFrame]]:
    volume_sitk = numpy_to_sitk(volume_hu, spacing)
    mask_sitk = numpy_to_sitk(mask, spacing)


    for feature_class in [RadiomicsFirstOrder, RadiomicsGLCM, RadiomicsGLRLM, RadiomicsGLSZM, RadiomicsNGTDM, RadiomicsShape]:
        feature_extractor = feature_class(volume_sitk, mask_sitk)
        feature_extractor.enableAllFeatures()
        names, values = zip(*feature_extractor.execute().items())

        names = np.array(names)
        values =  np.array(values, dtype=float).flatten()

        print(names, values)

        # Convert to DataFrame for easier handling
        df = pd.DataFrame([values], columns=names)
        yield feature_class.__name__, df


def extract_radiomics() -> pd.DataFrame:
    results = get_volumes_of_patients(patient_ids)

    print("-" * 40)
    all_rows = []

    for patient_id, (volume_hu, mask, spacing) in zip(patient_ids, results):
        feature_dfs = []
        for feature_class, feat_df in get_all_feature_map(volume_hu, mask, spacing):
            print(f"Extracted {len(feat_df)} features from {feature_class}:")
            print(feat_df)
            print("\n" + "=" * 40 + "\n" * 3)
            feature_dfs.append(feat_df)

        # combine all feature-class dfs (each 1 row) into one wide row
        patient_row = pd.concat(feature_dfs, axis=1)
        patient_row.insert(0, "Case ID", patient_id)
        all_rows.append(patient_row)

    # stack all patients into one final dataframe
    final_df = pd.concat(all_rows, axis=0, ignore_index=True)

    print(final_df)

        # firstOrder = RadiomicsFirstOrder(
        #     numpy_to_sitk(volume_hu, spacing), 
        #     numpy_to_sitk(mask, spacing)
        # )

        # firstOrder.enableAllFeatures()
        # values = firstOrder.execute()

        # print(f"Extracted {len(values)} first-order radiomics features:")
        # for key, val in values.items():
        #     print(f"{key}: {val}")

        # print("\n" + "=" * 40 + "\n" * 3)
        # features = extract_radiomics_features(volume_hu, mask, spacing)
        # print(f"Extracted {len(features)} radiomics features:")
        # for key, val in features.items():
        #     print(f"{key}: {val}")

        # print("\n" + "=" * 40 + "\n" * 3)


if __name__ == "__main__":
    # show_mask()
    # extract_radiomics()
    show_aligned_both()