
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))


import numpy as np
from cobra.io import CobraCase
from cobra.geometry import load_rtk_geometry

case = CobraCase("daten/A/A002")
geo = load_rtk_geometry(case.geometry_path())

angles = np.mod(geo.gantry_deg, 360.0)

# Circular differences, preserving scan direction
delta = (np.diff(angles) + 180) % 360 - 180

print("\nSmall angular increments:")
for i in np.where(np.abs(delta) < 0.1)[0]:
    print(
        f"Projection {i} -> {i+1}: "
        f"{angles[i]:.6f} -> {angles[i+1]:.6f}, "
        f"delta={delta[i]:.6f}"
    )

print("\nLargest angular gaps:")
idx = np.argsort(np.abs(delta))[::-1][:10]

for i in idx:
    print(
        f"Projection {i} -> {i+1}: "
        f"delta={delta[i]:.6f} degrees"
    )

# Check duplicate angles, including circular wraparound
rounded = np.round(angles, 5)
unique, counts = np.unique(rounded, return_counts=True)

print("\nRepeated rounded angles:")
for a, c in zip(unique[counts > 1], counts[counts > 1]):
    print(f"{a:.5f}: {c} occurrences")
