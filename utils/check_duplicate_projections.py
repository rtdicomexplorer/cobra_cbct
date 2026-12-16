
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))
import numpy as np
from cobra.io import CobraCase
from cobra.geometry import load_rtk_geometry

case = CobraCase("daten/A/A002")
geo = load_rtk_geometry(case.geometry_path())

proj, _ = case.projections(False)

pairs = [(2, 3), (354, 355)]

for i, j in pairs:
    a = proj[i].astype(np.float32)
    b = proj[j].astype(np.float32)

    diff = a - b

    print(f"\nProjection {i} vs {j}")
    print("Angles:", geo.gantry_deg[i], geo.gantry_deg[j])
    print("Mean absolute difference:", np.mean(np.abs(diff)))
    print("RMSE:", np.sqrt(np.mean(diff**2)))
    print("Correlation:", np.corrcoef(a.ravel(), b.ravel())[0, 1])
    print("Identical pixels:", np.mean(a == b))
