import sys
from pathlib import Path
PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))


import numpy as np
import SimpleITK as sitk
import matplotlib.pyplot as plt

case_dir = Path("daten/A/A002")

# Load clinical projections
raw_img = sitk.ReadImage(str(case_dir / "projections.mha"))
raw = sitk.GetArrayFromImage(raw_img)

# Select a projection near the middle of the acquisition
index = raw.shape[0] // 2
projection = raw[index].astype(np.float32)

# Saturation mask
saturation = projection == 65535

# Current global I0 estimate
i0 = np.percentile(raw[:, ::4, ::4], 99.5)

# Reproduce the current intensity-to-line-integral conversion
line_integral = -np.log(
    np.maximum(projection, 1.0) / i0
)
line_integral = np.maximum(line_integral, 0.0)

# Saturation percentage per detector column
sat_per_column = np.mean(raw == 65535, axis=(0, 1)) * 100

fig, axes = plt.subplots(2, 2, figsize=(14, 10))

im0 = axes[0, 0].imshow(projection, cmap="gray", vmin=0, vmax=65535)
axes[0, 0].set_title(f"Raw projection #{index}")
plt.colorbar(im0, ax=axes[0, 0])

im1 = axes[0, 1].imshow(saturation, cmap="gray")
axes[0, 1].set_title("Saturation mask (65535)")
plt.colorbar(im1, ax=axes[0, 1])

im2 = axes[1, 0].imshow(line_integral, cmap="gray", vmin=0, vmax=4)
axes[1, 0].set_title("Line integrals")
plt.colorbar(im2, ax=axes[1, 0])

axes[1, 1].plot(sat_per_column)
axes[1, 1].set_title("Saturated pixels per detector column")
axes[1, 1].set_xlabel("Detector column")
axes[1, 1].set_ylabel("Saturated pixels (%)")
axes[1, 1].grid(True)

for ax in axes.flat:
    if ax is not axes[1, 1]:
        ax.set_xlabel("Detector u")
        ax.set_ylabel("Detector v")

plt.tight_layout()
plt.show()

print(f"I0 estimate: {i0:.2f}")
print(f"Selected view saturation: {saturation.mean() * 100:.2f}%")
print(f"Overall saturation: {np.mean(raw == 65535) * 100:.2f}%")
