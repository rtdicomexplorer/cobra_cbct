"""I/O für COBRA-Fälle (MHA, YAML, RTK-Geometrie-XML)."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

# Fallback, falls keine Referenz-Rekonstruktion im Fall-Ordner liegt
DEFAULT_VOL_SIZE_XYZ = (410, 410, 264)
DEFAULT_VOL_SPACING = (1.0, 1.0, 1.0)
DEFAULT_VOL_ORIGIN = (-204.5, -204.5, -131.5)


def _sitk():
    import SimpleITK as sitk  # lazy import, damit Tests ohne SimpleITK laufen

    return sitk


def read_mha(path):
    """Liest ein Bild. Rückgabe: (numpy-Array [z, y, x], sitk.Image)."""
    sitk = _sitk()
    img = sitk.ReadImage(str(path))
    return sitk.GetArrayFromImage(img), img


def read_header(path):
    """Liest nur den Header: (size_xyz, spacing_xyz, origin_xyz)."""
    sitk = _sitk()
    r = sitk.ImageFileReader()
    r.SetFileName(str(path))
    r.ReadImageInformation()
    return tuple(r.GetSize()), tuple(r.GetSpacing()), tuple(r.GetOrigin())



def write_volume(
    arr,
    path,
    spacing=None,
    origin=None,
    dtype=np.float32,
    reference_img=None,
):
    """Schreibt ein Volumen [z, y, x] als MHA.

    Wenn reference_img angegeben ist, werden Size, Spacing,
    Origin und Direction aus dem Referenzbild übernommen.
    Das Array muss bereits in dessen Voxelindex-Orientierung vorliegen.
    """
    sitk = _sitk()
    arr = np.asarray(arr, dtype=dtype)

    img = sitk.GetImageFromArray(arr)

    if reference_img is not None:
        if img.GetSize() != reference_img.GetSize():
            raise ValueError(
                f"Arraygröße {img.GetSize()} stimmt nicht mit "
                f"Referenzgröße {reference_img.GetSize()} überein."
            )

        img.CopyInformation(reference_img)

    else:
        if spacing is None or origin is None:
            raise ValueError(
                "Ohne reference_img müssen spacing und origin angegeben werden."
            )

        img.SetSpacing(tuple(float(s) for s in spacing))
        img.SetOrigin(tuple(float(o) for o in origin))

    sitk.WriteImage(img, str(path), useCompression=True)



@dataclass
class CobraCase:
    """Ein COBRA-Fall = Ordner mit den MHA-Dateien, YAMLs und der Geometrie-XML."""

    root: Path

    def __post_init__(self):
        self.root = Path(self.root)
        if not self.root.is_dir():
            raise FileNotFoundError(f"Fall-Ordner nicht gefunden: {self.root}")

    def file(self, name: str) -> Path:
        p = self.root / name
        if not p.exists():
            raise FileNotFoundError(f"{p} fehlt")
        return p

    def has(self, name: str) -> bool:
        return (self.root / name).exists()

    def projections(self, simulated: bool = False):
        """Projektionsstapel als [Winkel, v (Zeilen), u (Spalten)] + sitk.Image."""
        name = "projections_simulated.mha" if simulated else "projections.mha"
        return read_mha(self.file(name))

    def geometry_path(self) -> Path:
        xmls = sorted(self.root.glob("*.xml"))
        if not xmls:
            raise FileNotFoundError(f"Keine *.xml (RTK-Geometrie) in {self.root}")
        if len(xmls) > 1:
            print(f"[warn] mehrere XML-Dateien, nehme {xmls[0].name}")
        return xmls[0]

    def yaml_all(self) -> dict:
        import yaml

        merged: dict = {}
        for p in sorted(list(self.root.glob("*.yaml")) + list(self.root.glob("*.yml"))):
            with open(p, "r", encoding="utf-8") as f:
                d = yaml.safe_load(f) or {}
            if isinstance(d, dict):
                merged.update(d)
        return merged

    def volume_grid(self):
        """Rekonstruktionsgitter (size_xyz, spacing_xyz, origin_xyz).

        Wird aus cbct_rtk.mha übernommen (gleiches Gitter wie die Referenzen).
        """
        for name in ("cbct_rtk.mha", "cbct_clinical.mha", "fov_cbct.mha"):
            if self.has(name):
                return read_header(self.root / name)
        return DEFAULT_VOL_SIZE_XYZ, DEFAULT_VOL_SPACING, DEFAULT_VOL_ORIGIN
