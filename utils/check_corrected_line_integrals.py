
from pathlib import Path
import numpy as np
import SimpleITK as sitk

path = Path("daten/A/A002/projections.mha")

image = sitk.ReadImage(str(path))
raw = sitk.GetArrayFromImage(image).astype(np.float32)

# Calculated from reconstruction.yaml
i0 = 225075.2

# Elekta intensity-to-line-integral conversion
eps = 1.0
ratio = np.maximum(raw, eps) / i0
line_integrals = -np.log(ratio)
line_integrals = np.maximum(line_integrals, 0.0)

print("========== CORRECTED ELEKTA LINE INTEGRALS ==========")
print(f"I0: {i0:.2f}")
print(f"Shape: {line_integrals.shape}")
print(f"Min: {line_integrals.min():.6f}")
print(f"Max: {line_integrals.max():.6f}")
print(f"Mean: {line_integrals.mean():.6f}")
print(f"Std: {line_integrals.std():.6f}")

for p in [0, 0.1, 1, 5, 25, 50, 75, 95, 99, 99.9, 100]:
    print(
        f"P{p:5.1f}: "
        f"{np.percentile(line_integrals, p):.6f}"
    )

print("\n========== SATURATED PIXELS ==========")

mask = raw == 65535
print(f"Count: {np.count_nonzero(mask):,}")
print(f"Percentage: {mask.mean() * 100:.4f}%")
print(f"Mean line integral at 65535: {line_integrals[mask].mean():.6f}")

print("\n========== PER-VIEW STATISTICS ==========")

view_means = line_integrals.mean(axis=(1, 2))

print(f"Mean: {view_means.mean():.6f}")
print(f"Min:  {view_means.min():.6f}")
print(f"Max:  {view_means.max():.6f}")
print(f"Std:  {view_means.std():.6f}")
