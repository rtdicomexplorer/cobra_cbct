"""RTK-3D-Kreisgeometrie (XML) -> ASTRA `cone_vec`-Vektoren.

Koordinatensystem (ASTRA): Rotationsachse = z. Bei Winkel a gilt
    e_u   = ( cos a,  sin a, 0)   Detektor-Spaltenrichtung (u)
    e_src = ( sin a, -cos a, 0)   Richtung Isozentrum -> Quelle
    e_z   = (0, 0, 1)             Detektor-Zeilenrichtung (v) = Rotationsachse
Quelle:          S = SID * e_src (+ Quell-Offsets)
Isozentrums-Projektion auf der Detektorebene: P = (SID - SDD) * e_src
Detektor-Mittelpunkt: D = P - u_iso * e_u - v_iso * e_z
    (u_iso, v_iso = Lage der Isozentrums-Projektion relativ zur Detektormitte, in mm)

ACHTUNG: Vorzeichen-Konventionen (Drehsinn, Offset-Vorzeichen) zwischen RTK/XVI und
ASTRA sind nicht verifiziert. Deshalb gibt es `angle_sign`, `offset_sign` und den
Befehl `scan`, der die Varianten gegen cbct_rtk.mha testet.
"""
from __future__ import annotations

import warnings
import xml.etree.ElementTree as ET
from dataclasses import dataclass

import numpy as np


@dataclass
class CircularGeometry:
    sid: np.ndarray  # [n] Source-Isocenter-Distance (mm)
    sdd: np.ndarray  # [n] Source-Detector-Distance (mm)
    gantry_deg: np.ndarray
    off_x: np.ndarray  # ProjectionOffsetX (mm)
    off_y: np.ndarray  # ProjectionOffsetY (mm)
    in_plane_deg: np.ndarray
    out_plane_deg: np.ndarray
    src_off_x: np.ndarray
    src_off_y: np.ndarray

    @property
    def n(self) -> int:
        return len(self.gantry_deg)


def first_projection_tags(path) -> dict:
    """Tag -> Text der ersten <Projection> (zum Prüfen, was die XML wirklich enthält)."""
    root = ET.parse(path).getroot()
    p = root.find("Projection")
    return {c.tag: (c.text or "").strip()[:80] for c in p} if p is not None else {}


def load_rtk_geometry(path) -> CircularGeometry:
    root = ET.parse(path).getroot()
    projs = root.findall("Projection")
    if not projs:
        raise ValueError("Keine <Projection>-Einträge in der Geometrie-XML")

    def glob(tag):
        t = root.findtext(tag)
        return float(t) if t not in (None, "") else None

    sid0, sdd0 = glob("SourceToIsocenterDistance"), glob("SourceToDetectorDistance")

    def val(p, tag, default):
        t = p.findtext(tag)
        return float(t) if t not in (None, "") else default

    if projs[0].find("GantryAngle") is None:
        raise ValueError(
            "GantryAngle fehlt in <Projection>. Vorhandene Tags: "
            f"{list(first_projection_tags(path))} -> Parser in geometry.py anpassen."
        )

    def col(tag, default):
        return np.array([val(p, tag, default) for p in projs], dtype=np.float64)

    geo = CircularGeometry(
        sid=col("SourceToIsocenterDistance", sid0 if sid0 is not None else np.nan),
        sdd=col("SourceToDetectorDistance", sdd0 if sdd0 is not None else np.nan),
        gantry_deg=col("GantryAngle", 0.0),
        off_x=col("ProjectionOffsetX", 0.0),
        off_y=col("ProjectionOffsetY", 0.0),
        in_plane_deg=col("InPlaneAngle", 0.0),
        out_plane_deg=col("OutOfPlaneAngle", 0.0),
        src_off_x=col("SourceOffsetX", 0.0),
        src_off_y=col("SourceOffsetY", 0.0),
    )
    if np.isnan(geo.sid).any() or np.isnan(geo.sdd).any():
        raise ValueError("SID/SDD nicht gefunden (weder global noch pro Projektion)")
    if np.abs(geo.in_plane_deg).max() > 1e-3 or np.abs(geo.out_plane_deg).max() > 1e-3:
        warnings.warn("InPlaneAngle/OutOfPlaneAngle != 0 werden aktuell NICHT berücksichtigt.")
    return geo


def to_astra_vectors(
    geo: CircularGeometry,
    du: float,
    dv: float,
    offset_sign: float = 1.0,
    angle_sign: float = 1.0,
    angle_offset_deg: float = 0.0,
    n: int | None = None,
) -> np.ndarray:
    """Erzeugt ASTRA-`cone_vec`-Vektoren [n, 12] (src, det, u, v) in mm."""
    n = geo.n if n is None else n
    a = np.deg2rad(angle_sign * geo.gantry_deg[:n] + angle_offset_deg)
    c, s, z = np.cos(a), np.sin(a), np.zeros(n)
    e_u = np.stack([c, s, z], axis=1)
    e_src = np.stack([s, -c, z], axis=1)
    e_z = np.tile([0.0, 0.0, 1.0], (n, 1))

    sid, sdd = geo.sid[:n, None], geo.sdd[:n, None]
    src = sid * e_src + geo.src_off_x[:n, None] * e_u + geo.src_off_y[:n, None] * e_z
    iso_proj = (sid - sdd) * e_src
    det = iso_proj - (offset_sign * geo.off_x[:n, None]) * e_u - (offset_sign * geo.off_y[:n, None]) * e_z
    return np.concatenate([src, det, du * e_u, dv * e_z], axis=1)
