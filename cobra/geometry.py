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
    u_shift: float = 0.0,
) -> np.ndarray:
    """Erzeugt ASTRA-`cone_vec`-Vektoren [n, 12] (src, det, u, v) in mm.

    u_shift: Verschiebung der Detektormitte entlang +u (mm), z. B. nach Detektor-Erweiterung.
    """
    n = geo.n if n is None else n
    a = np.deg2rad(angle_sign * geo.gantry_deg[:n] + angle_offset_deg)
    c, s, z = np.cos(a), np.sin(a), np.zeros(n)
    e_u = np.stack([c, s, z], axis=1)
    e_src = np.stack([s, -c, z], axis=1)
    e_z = np.tile([0.0, 0.0, 1.0], (n, 1))

    sid, sdd = geo.sid[:n, None], geo.sdd[:n, None]
    src = sid * e_src + geo.src_off_x[:n, None] * e_u + geo.src_off_y[:n, None] * e_z
    iso_proj = (sid - sdd) * e_src
    det = iso_proj - (offset_sign * geo.off_x[:n, None] - u_shift) * e_u - (offset_sign * geo.off_y[:n, None]) * e_z
    return np.concatenate([src, det, du * e_u, dv * e_z], axis=1)


def angular_weights_deg(gantry_deg) -> np.ndarray:
    """Winkelgewicht pro Projektion (Grad) = halber Abstand zu den beiden Nachbarwinkeln.

    Zirkulär (Winkel mod 360), unabhängig von der Reihenfolge der Projektionen. Die Summe
    ist 360 Grad, wenn der Kreis geschlossen abgedeckt ist. Dicht beieinander liegende
    Winkel (Gantry steht noch, Duplikate) bekommen entsprechend wenig Gewicht.
    """
    a = np.mod(np.asarray(gantry_deg, dtype=np.float64), 360.0)
    n = a.size
    order = np.argsort(a, kind="stable")
    s = a[order]
    gaps = np.diff(np.concatenate([s, [s[0] + 360.0]]))  # gaps[i] = s[i+1] - s[i]
    w_sorted = 0.5 * (gaps + np.roll(gaps, 1))
    w = np.empty(n)
    w[order] = w_sorted
    return w

def angular_quadrature_weights(angles_deg: np.ndarray):
    """
    Calculate periodic trapezoidal angular weights.

    Input:
        angles_deg: acquisition-order gantry angles [n], degrees.

    Output:
        weights: angular integration weights [n], radians.
        diagnostics: angular sampling diagnostics.
    """
    angles = np.asarray(angles_deg, dtype=np.float64)

    if angles.ndim != 1 or len(angles) < 3:
        raise ValueError("Mindestens 3 Projektionswinkel erforderlich.")

    if not np.all(np.isfinite(angles)):
        raise ValueError("Ungültige Gantry-Winkel.")

    beta = np.unwrap(np.deg2rad(angles))
    increments = np.diff(beta)

    nonzero = increments[np.abs(increments) > 1e-10]
    if nonzero.size == 0:
        raise ValueError("Keine Winkelbewegung erkannt.")

    direction = 1.0 if np.median(nonzero) > 0 else -1.0
    beta *= direction
    increments = np.diff(beta)

    if np.any(increments < -1e-7):
        raise ValueError(
            "Nicht monotone Winkelreihenfolge erkannt. "
            "Akquisitionsreihenfolge und Geometrie prüfen."
        )

    # Kleine numerische negative Unterschiede auf null setzen.
    increments = np.maximum(increments, 0.0)

    coverage = beta[-1] - beta[0]
    closing_gap = 2.0 * np.pi - coverage
    typical = float(np.median(increments[increments > 1e-7]))
    if closing_gap > 5.0 * typical:
        raise ValueError(
            f"Kurzscan erkannt (Abdeckung {np.rad2deg(coverage):.1f}°, Schließungslücke "
            f"{np.rad2deg(closing_gap):.1f}°). Parker-Gewichtung nötig, periodische Gewichte nicht gültig."
        )

    if closing_gap < -1e-4:
        raise ValueError(
            f"Angular coverage exceeds 360 degrees: "
            f"{np.rad2deg(coverage):.3f}"
        )

    closing_gap = max(closing_gap, 0.0)

    # Periodische trapezoidale Gewichte.
    previous = np.concatenate(([closing_gap], increments))
    following = np.concatenate((increments, [closing_gap]))

    weights = 0.5 * (previous + following)

    # Duplicate angles erhalten zusammen nur ihr gemeinsames
    # geometrisches Integrationsgewicht.
    if not np.all(np.isfinite(weights)) or weights.sum() <= 0:
        raise ValueError("Ungültige Winkelgewichte.")

    diagnostics = {
        "n_projections": len(angles),
        "direction": int(direction),
        "coverage_deg": float(np.rad2deg(coverage)),
        "mean_increment_deg": float(np.rad2deg(np.mean(increments))),
        "min_increment_deg": float(np.rad2deg(np.min(increments))),
        "max_increment_deg": float(np.rad2deg(np.max(increments))),
        "duplicate_angles": int(np.count_nonzero(increments < 1e-7)),
        "irregular": bool(
            np.std(increments) > np.deg2rad(0.01)
            or np.any(increments < 1e-7)
        ),
    }

    return weights.astype(np.float64), diagnostics
