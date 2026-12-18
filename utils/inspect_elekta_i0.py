
from pathlib import Path
import yaml

path = Path("daten/A/A002/reconstruction.yaml")

with open(path, "r", encoding="utf-8") as f:
    data = yaml.safe_load(f)

recon = data.get("RECONSTRUCTION", {})

keys = [
    "tubema",
    "tubekvlength",
    "kvfilter",
    "floodimagefilterma",
    "floodimagefilterms",
    "floodimagefilternorm",
    "floodimageopenma",
    "floodimageopenms",
    "floodimageopennorm",
]

print("========== ELEKTA RECONSTRUCTION PARAMETERS ==========")

for key in keys:
    print(f"{key:30s}: {recon.get(key, 'NOT FOUND')}")

print("\n========== CALCULATED I0 ==========")

try:
    ma_scan = float(recon["tubema"])
    ms_scan = float(recon["tubekvlength"])
    kv_filter = recon["kvfilter"]

    if kv_filter == "F1":
        ma_air = float(recon["floodimagefilterma"])
        ms_air = float(recon["floodimagefilterms"])
        i0_norm = float(recon["floodimagefilternorm"])
    elif kv_filter == "F0":
        ma_air = float(recon["floodimageopenma"])
        ms_air = float(recon["floodimageopenms"])
        i0_norm = float(recon["floodimageopennorm"])
    else:
        raise ValueError(f"Unknown kvfilter: {kv_filter}")

    i0 = i0_norm * (ma_scan * ms_scan) / (ma_air * ms_air)

    print(f"Scan mA:       {ma_scan}")
    print(f"Scan ms:       {ms_scan}")
    print(f"Air mA:        {ma_air}")
    print(f"Air ms:        {ms_air}")
    print(f"I0 norm:       {i0_norm}")
    print(f"Calculated I0: {i0}")

except Exception as e:
    print("Could not calculate I0:", e)
