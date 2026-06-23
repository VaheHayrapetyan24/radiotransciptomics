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

import pydicom
import matplotlib

matplotlib.use("TkAgg")
import matplotlib.pyplot as plt
import numpy as np





dcm_paths = [
# "/media/vahe/Samsung SSD980/imaging_project/manifest-1622561851074/NSCLC Radiogenomics/R01-001/09-06-1990-NA-CT CHEST ABD PELVIS WITH CON-98785/1000.000000-3D Slicer segmentation result-67652/1-1.dcm",
# "/media/vahe/Samsung SSD980/imaging_project/manifest-1622561851074/NSCLC Radiogenomics/R01-002/09-20-1990-NA-CT THORAX-55296/1000.000000-3D Slicer segmentation result-74062/1-1.dcm",
"/media/vahe/Samsung SSD980/imaging_project/manifest-1622561851074/NSCLC Radiogenomics/R01-146/08-28-1996-NA-CT Chest Reference Only-27444/1000.000000-ePAD Generated DSO Dec-22-1434-03566/1-1.dcm"
]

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