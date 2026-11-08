import matplotlib

matplotlib.use("TkAgg")
import matplotlib.pyplot as plt
import numpy as np
import os





# ct_paths = [
#     "./data/ct_patches/R01-146.npy"
# ]

# path_name = "./data/ct_patches/R01-146.npy"

for n in [3]:
# for n in [23, 133, 149, 151, 152, 157, 160]:
    npy_path = f"./data/ct_patches_128/R01-{n:03d}.npy"
    if not os.path.exists(npy_path):
        print(f"File not found: {npy_path}, skipping.")
        continue
    try:
        vol = np.load(npy_path)
    except Exception as e:
        print(f"Failed to load {npy_path}: {e}")
        continue

    print(f"Unique values in volume: {np.unique(vol)}, shape: {vol.shape} for {npy_path} \n\n")


    # def normalize_slice(img):
    #     img = img.astype(np.float32)
    #     mn, mx = img.min(), img.max()
    #     if mx > mn:
    #         img = (img - mn) / (mx - mn)
    #     return img

    plt.ion()
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(8, 4))

    # Ensure volume has shape (n_vols, z, y, x)
    if vol.ndim == 3:
        vol = vol[np.newaxis, ...]

    # If there's only one volume, duplicate it so we can show two side-by-side
    if vol.shape[0] < 2:
        vol = np.repeat(vol, 2, axis=0)

    img1 = ax1.imshow(vol[0, 0], cmap="gray", vmin=0, vmax=1)
    img2 = ax2.imshow(vol[1, 0], cmap="gray", vmin=0, vmax=1)
    ax1.set_title("z = 0 (vol 0)")
    ax2.set_title("z = 0 (vol 1)")
    ax1.axis("off")
    ax2.axis("off")

    for z in range(vol.shape[1] - 1, -1, -1):
        img1.set_data(vol[0, z])
        img2.set_data(vol[1, z])
        ax1.set_title(f"z = {z} (vol 0)")
        ax2.set_title(f"z = {z} (vol 1)")
        fig.canvas.draw_idle()
        plt.pause(0.08)

    plt.ioff()
    plt.show()

# Save the middle slice from each channel for one quick export
    # os.makedirs("./temp", exist_ok=True)
    # for i in range(vol.shape[1]):
    #     plt.imsave(f"./temp/ct_{i}.png", vol[0, i], cmap="gray")
    #     plt.imsave(f"./temp/mask_{i}.png", vol[1, i], cmap="gray")
    #     print("Saved ./temp/i_ct.png and /temp/i_mask.png")