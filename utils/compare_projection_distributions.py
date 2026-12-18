
from pathlib import Path
import numpy as np
import SimpleITK as sitk

case_dir = Path("daten/A/A002")

for filename in [
    "projections.mha",
    "projections_simulated.mha",
]:
    path = case_dir / filename

    image = sitk.ReadImage(str(path))
    data = sitk.GetArrayFromImage(image)

    print(f"\n========== {filename} ==========")
    print("Shape:", data.shape)
    print("Dtype:", data.dtype)
    print("Min:", data.min())
    print("Max:", data.max())
    print("Mean:", data.mean())
    print("Std:", data.std())

    for percentile in [1, 5, 25, 50, 75, 90, 95, 99, 99.5, 99.9]:
        print(
            f"P{percentile:5.1f}: "
            f"{np.percentile(data, percentile):.2f}"
        )

    print(
        "65535 percentage:",
        100.0 * np.mean(data == 65535)
    )

    print(
        "Unique values:",
        len(np.unique(data))
    )
