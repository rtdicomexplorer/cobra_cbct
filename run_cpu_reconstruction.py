
from pathlib import Path
from statistics import mode
import time
import numpy as np

from cobra.cli import _load_ref, _to_hu
from cobra.io import CobraCase, write_volume
from cobra.pipeline import (
    FDKConfig,
    reconstruct_fdk,
)


#descrizione

#Livello; Responsabilità; File

#Reconstruction; Ricostruzione tomografica; pipeline.py, fdk_cpu.py, fdk.py

#Post-processing; Conversione HU, clipping, orientamento; cli.py, metrics.py, orient.py

#Validation; Confronto con reference; metrics.py, cli.py



# -------------------------------------------------
# 1. Dataset
# -------------------------------------------------

case_dir = Path(r"daten\A\A002")

case = CobraCase(case_dir)

# -------------------------------------------------
# 2. Configuration
# -------------------------------------------------




cfg = FDKConfig(
    simulated=False,
    backend="cpu",
    proj_bin=1,
    vox_factor=1,
    filter_type="ram-lak",
    proj_mode="intensity",
    i0_mode="global",
    i0_percentile=99.5,
    offset_sign=-1.0,
    angle_sign=1.0,
    angle_offset_deg=0.0,
)

# -------------------------------------------------
# 3. Reconstruction
# -------------------------------------------------

print("Starting CPU FDK reconstruction...")

start = time.time()

mu, size, spacing, origin = reconstruct_fdk(
    case,
    cfg,
)
# 1- Conversione in HU
#hu = _to_hu(mu, case)
# standard HU=1000 (μ-μwater)/μwater
#calbrated
 #HU=aμ+b with given a and b


# 2-Clipping
#hu = np.clip(hu, -1024, 3071)

# 3 Caricamento delle reference + maschera di validità

# ref, mask = _load_ref(
#      case,
#      cfg.vox_factor,
#     case.ref,
#     case.ref_valid_above
# )

# 4-Orientatmento
#5- Validazione 
#case
elapsed = time.time() - start
#Qui viene confrontato il volume ricostruito con cbct_rtk.mha. i parametri sono: 
#NCC Correlazione strutturale

#MAE Errore assoluto medio

#RMSE Errore quadratico medio

#Fit slope Pendenza della calibrazione lineare

#Fit intercept Intercetta della calibrazione

print("\nReconstruction completed!")

print("Size:", size)
print("Spacing:", spacing)
print("Origin:", origin)

print("Mu min:", np.min(mu))
print("Mu max:", np.max(mu))
print("Mu mean:", np.mean(mu))
print("Elapsed time:", elapsed, "seconds")

# -------------------------------------------------
# 4. Save reconstructed volume
# -------------------------------------------------

output_path =  "out/test_cbct_fdk_cpu.mha"

write_volume(
    mu,
    output_path,
    spacing=spacing,
    origin=origin,
    dtype=np.float32,
)

print("\nSaved:", output_path)
