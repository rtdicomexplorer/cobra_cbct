
"""Volume inspection and visualization for MetaImage (.mha/.mhd)."""
from __future__ import annotations

import numpy as np
import SimpleITK as sitk
import matplotlib.pyplot as plt


def inspect_volume(path, output=None, slices=None):
    img = sitk.ReadImage(str(path))
    vol = sitk.GetArrayFromImage(img)  # [z, y, x]

    print("\n========== VOLUME INFORMATION ==========")
    print(f"File:      {path}")
    print(f"Dimensions (x,y,z): {img.GetSize()}")
    print(f"Spacing:   {img.GetSpacing()}")
    print(f"Origin:    {img.GetOrigin()}")
    print(f"Direction: {img.GetDirection()}")
    print(f"Pixel type: {img.GetPixelIDTypeAsString()}")
    print(f"Array shape (z,y,x): {vol.shape}")

    print("\n========== INTENSITY STATISTICS ==========")
    print(f"Min:       {np.min(vol):.3f}")
    print(f"Max:       {np.max(vol):.3f}")
    print(f"Mean:      {np.mean(vol):.3f}")
    print(f"Std:       {np.std(vol):.3f}")

    for p in [0.1, 1, 5, 25, 50, 75, 95, 99, 99.9]:
        print(f"P{p:5.1f}:    {np.percentile(vol, p):.3f}")

    nz, ny, nx = vol.shape

    if slices is None:
        slices = (nz // 2, ny // 2, nx // 2)
    else:
        slices = (
            nz // 2 if slices[0] is None else slices[0],
            ny // 2 if slices[1] is None else slices[1],
            nx // 2 if slices[2] is None else slices[2],
        )

    iz, iy, ix = slices

    if not (0 <= iz < nz and 0 <= iy < ny and 0 <= ix < nx):
        raise ValueError("Slice index outside volume dimensions.")

    fig, axes = plt.subplots(1, 3, figsize=(16, 6))

    vmin, vmax = np.percentile(vol, [1, 99])

    axes[0].imshow(vol[iz, :, :], cmap="gray",
                   vmin=vmin, vmax=vmax, origin="upper")
    axes[0].set_title(f"Axial (Z={iz})")

    axes[1].imshow(vol[:, iy, :], cmap="gray",
                   vmin=vmin, vmax=vmax, origin="upper")
    axes[1].set_title(f"Coronal (Y={iy})")

    axes[2].imshow(vol[:, :, ix], cmap="gray",
                   vmin=vmin, vmax=vmax, origin="upper")
    axes[2].set_title(f"Sagittal (X={ix})")

    for ax in axes:
        ax.axis("off")

    fig.suptitle(str(path))
    plt.tight_layout()

    if output:
        fig.savefig(output, dpi=150, bbox_inches="tight")
        print(f"\nSaved visualization: {output}")

    plt.show()

    return img, vol
