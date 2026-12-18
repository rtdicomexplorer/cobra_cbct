
import sys
from pathlib import Path
PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from __future__ import annotations

import argparse

import numpy as np
import SimpleITK as sitk

from cobra.preprocess import to_line_integrals


def print_statistics(name, data):
    """Print basic statistics for a projection array."""
    x = np.asarray(data, dtype=np.float64)
    finite = np.isfinite(x)
    values = x[finite]

    percentiles = [0, 0.1, 1, 5, 25, 50, 75, 95, 99, 99.9, 100]

    print(f"\n========== {name} ==========")
    print(f"Shape:       {x.shape}")
    print(f"Data type:   {np.asarray(data).dtype}")
    print(f"Finite:      {finite.sum():,} / {x.size:,}")
    print(f"NaN/Inf:     {(~finite).sum():,}")

    if values.size == 0:
        print("No finite values!")
        return

    print(f"Min:         {values.min():.6f}")
    print(f"Max:         {values.max():.6f}")
    print(f"Mean:        {values.mean():.6f}")
    print(f"Std:         {values.std():.6f}")

    for p in percentiles:
        print(f"P{p:5.1f}:      {np.percentile(values, p):.6f}")

    print(f"Zero pixels: {(x == 0).sum():,} ({100*np.mean(x == 0):.4f}%)")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--case", required=True, help="COBRA case directory")
    args = parser.parse_args()

    case_dir = Path(args.case)
    projection_file = case_dir / "projections.mha"

    if not projection_file.exists():
        raise FileNotFoundError(projection_file)

    print("Loading:", projection_file)

    image = sitk.ReadImage(str(projection_file))
    raw = sitk.GetArrayFromImage(image)

    print("\n========== IMAGE INFORMATION ==========")
    print("File:", projection_file)
    print("Dimensions:", image.GetSize())
    print("Spacing:", image.GetSpacing())
    print("Pixel type:", image.GetPixelIDTypeAsString())

    print_statistics("RAW PROJECTIONS", raw)

    # Saturation analysis for integer detector data
    if np.issubdtype(raw.dtype, np.integer):
        dtype_max = np.iinfo(raw.dtype).max
        saturated = raw == dtype_max

        print("\n========== SATURATION ANALYSIS ==========")
        print("Integer dtype maximum:", dtype_max)
        print("Saturated pixels:", saturated.sum())
        print(f"Saturated percentage: {100*saturated.mean():.6f}%")

        per_view = saturated.reshape(raw.shape[0], -1).sum(axis=1)
        views_with_saturation = np.count_nonzero(per_view)

        print("Views containing saturation:", views_with_saturation)
        print("Maximum saturated pixels in one view:", per_view.max())

    # Apply exactly the same conversion used by the FDK pipeline.
    line_integrals = to_line_integrals(
        raw,
        mode="intensity",
        i0_mode="global",
        i0_percentile=99.5,
        dark=0.0,
        scatter_frac=0.0,
        i0=None,
    )

    print_statistics("LINE INTEGRALS", line_integrals)

    # Detector variation: average intensity in four detector regions.
    print("\n========== DETECTOR REGION ANALYSIS ==========")

    _, nv, nu = raw.shape

    regions = {
        "left":  raw[:, :, :nu // 4],
        "center-left": raw[:, :, nu // 4:nu // 2],
        "center-right": raw[:, :, nu // 2:3 * nu // 4],
        "right": raw[:, :, 3 * nu // 4:],
    }

    for name, region in regions.items():
        print(f"{name:15s}: mean={region.mean():.3f}, "
              f"std={region.std():.3f}")

    # Per-view line-integral statistics
    print("\n========== PER-VIEW LINE INTEGRALS ==========")
    view_means = line_integrals.mean(axis=(1, 2))

    print(f"Mean across views: {view_means.mean():.6f}")
    print(f"Minimum view mean: {view_means.min():.6f}")
    print(f"Maximum view mean: {view_means.max():.6f}")
    print(f"Std of view means: {view_means.std():.6f}")

    print("\nDiagnostic completed.")


if __name__ == "__main__":
    main()
