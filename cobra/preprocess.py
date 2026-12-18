"""Projektions-Vorverarbeitung."""
from __future__ import annotations

import numpy as np


def to_line_integrals(
    proj,
    mode: str = "intensity",
    i0=None,
    i0_mode: str = "global",
    i0_percentile: float = 99.5,
    scale: float = 1.0,
    eps: float = 1.0,
    dark: float = 0.0,
    scatter_frac: float = 0.0,
) -> np.ndarray:
    """Rohdaten -> Linienintegrale p = -ln(I / I0).

    mode="intensity":     proj sind Intensitäten (Luft = hoher Wert) -> -ln(I/I0)
    mode="line_integral": proj sind schon Linienintegrale (evtl. skaliert) -> proj * scale

    ACHTUNG: Ob die COBRA-Projektionen Intensitäten oder skalierte Linienintegrale sind,
    muss mit `inspect-proj` geprüft werden (Luft = Maximum -> Intensität).
    dark: konstanter Offset, der vor dem Logarithmus von I (und I0) abgezogen wird.
    scatter_frac: einfaches Streustrahlungsmodell: pro Projektion k wird S_k = scatter_frac * mean(I_k)
        gleichmäßig über den Detektor von I UND I0 abgezogen (Streuung addiert sich auch in Luft).
        Hebt vor allem stark geschwächte Strahlen an -> weniger Cupping, größere HU-Spreizung.
    """
    p = np.asarray(proj, dtype=np.float32)
    if mode == "line_integral":
        return p * np.float32(scale)
    if mode != "intensity":
        raise ValueError(f"unbekannter mode: {mode}")

    # Sättigung: uint16-Pixel am Maximum sind abgeschnitten (Luft); sie bekommen unten p = 0,
    # auch wenn ein größerer i0 vorgegeben wird (sonst fälschlich p = ln(i0/65535) > 0).
    pa = np.asarray(proj)
    sat_mask = (pa >= np.iinfo(pa.dtype).max) if pa.dtype.kind in "ui" else None

    if dark:
        # konstanter Dunkelwert (Detektor-Offset), der in den Rohdaten noch enthalten sein könnte
        p = p - np.float32(dark)

    if i0 is None:
        if i0_mode == "global":
            i0 = np.percentile(p[:, ::4, ::4], i0_percentile)
        elif i0_mode == "per_pixel":
            # Experimentell: Luftwert pro Detektorpixel (fängt Bowtie-Profil ab),
            # aber verzerrt, wo der Patient in allen Winkeln im Strahl liegt.
            i0 = np.percentile(p, i0_percentile, axis=0)[None]
        else:
            raise ValueError(f"unbekannter i0_mode: {i0_mode}")
    if scatter_frac:
        sk = np.float32(scatter_frac) * p.mean(axis=(1, 2), keepdims=True)
        i0 = np.asarray(i0, dtype=np.float32) - sk
        p = p - sk
    out = -np.log(np.maximum(p, eps) / np.maximum(i0, eps))
    out = np.maximum(out, 0.0).astype(np.float32)  # I > I0 (Rauschen) -> 0
    if sat_mask is not None:
        out[sat_mask] = 0.0
    return out


def bin_projections(p: np.ndarray, f: int) -> np.ndarray:
    """f x f-Binning (Mittelwert) in v und u. Für schnelle Tests."""
    if f == 1:
        return p
    a, v, u = p.shape
    v2, u2 = v // f, u // f
    return p[:, : v2 * f, : u2 * f].reshape(a, v2, f, u2, f).mean(axis=(2, 4)).astype(np.float32)


def displaced_detector_weights(n_u: int, du: float, u_iso) -> np.ndarray:
    """Redundanz-Gewichte für Detektor-Offset (Half-Fan, 360°-Scan), Form [n_angles, n_u].

    u_iso: Lage der Isozentrums-Projektion relativ zur Detektormitte (mm), Skalar oder [n].
    Prinzip (Wang-Gewichtung): Im Überlappbereich |t| < a (t = Abstand zur Isozentrums-
    Projektion) wird sin-förmig übergeblendet, außerhalb auf der langen Seite gilt 1, auf
    der kurzen 0. Konjugierte Strahlen (t, -t) summieren sich zu 1. Wegen der
    FDK-Normierung für 360° (jeder Strahl doppelt) wird mit 2 multipliziert.
    Symmetrischer Detektor -> Gewichte = 1.
    """
    u_iso = np.atleast_1d(np.asarray(u_iso, dtype=np.float64))
    u = (np.arange(n_u) - (n_u - 1) / 2.0) * du
    t = u[None, :] - u_iso[:, None]
    t_lo, t_hi = t[:, 0] - du / 2, t[:, -1] + du / 2
    a = np.maximum(np.minimum(np.abs(t_lo), np.abs(t_hi)), 1e-6)
    sgn = np.where(t_hi > -t_lo, 1.0, -1.0)  # lange Seite positiv machen
    ts = sgn[:, None] * t
    w = 0.5 * (1.0 + np.sin(0.5 * np.pi * np.clip(ts / a[:, None], -1.0, 1.0)))
    w = 2.0 * w
    sym = np.abs(t_hi + t_lo) < du
    w[sym] = 1.0
    return w.astype(np.float32)


def extend_displaced_detector(p: np.ndarray, du: float, u_iso_mean: float):
    """Erweitert den Half-Fan-Detektor auf der kurzen Seite mit Nullen, bis er um die
    Isozentrums-Projektion symmetrisch ist.

    Warum: Nach dem Gewichten ist die Rampen-gefilterte Projektion auch auf der abgeschnittenen
    (kurzen) Seite ungleich 0 (der Rampenfilter ist nicht lokal) und wird für die exakte
    Rekonstruktion außerhalb des Überlappzylinders gebraucht. Ohne Erweiterung fehlt dieser
    Anteil -> Stufe bei r = Überlappradius.
    Rückgabe: (erweitertes Array, delta_mm = Verschiebung der Detektormitte entlang +u).
    """
    P = int(round(2.0 * abs(u_iso_mean) / du))
    if P < 1:
        return p, 0.0
    if u_iso_mean < 0:
        return np.pad(p, ((0, 0), (0, 0), (P, 0))), -0.5 * P * du
    return np.pad(p, ((0, 0), (0, 0), (0, P))), 0.5 * P * du

def inspect_duplicate_projections(proj, angles_deg, angle_tol=1e-5):
    """
    Detect identical images and repeated angular positions.
    Does not delete any projection.
    """
    proj = np.asarray(proj)
    angles = np.asarray(angles_deg, dtype=np.float64)

    result = {
        "exact_duplicates": [],
        "same_angle_different_image": [],
    }

    for i in range(1, len(angles)):
        if abs(angles[i] - angles[i - 1]) <= angle_tol:
            identical = np.array_equal(proj[i], proj[i - 1])

            if identical:
                result["exact_duplicates"].append((i - 1, i))
            else:
                result["same_angle_different_image"].append(
                    (i - 1, i)
                )

    return result


def elekta_to_line_integrals(proj, i0: float) -> np.ndarray:
    """
    Elekta intensity correction.

    Uses the acquisition-specific reference intensity I0.
    Does not treat uint16 maximum values as zero or invalid.
    """
    if not np.isfinite(i0) or i0 <= 0:
        raise ValueError(f"Invalid Elekta I0: {i0}")

    p = np.asarray(proj, dtype=np.float32)

    if not np.all(np.isfinite(p)):
        raise ValueError("Projection data contain NaN or Inf.")

    ratio = p / np.float32(i0)

    # Lower bound for numerical stability.
    ratio = np.maximum(ratio, np.float32(1.0 / 65535.0))

    return (-np.log(ratio)).astype(np.float32)


def simulated_to_line_integrals(proj) -> np.ndarray:
    """
    COBRA simulated projection conversion.

    Uses the uint16 intensity reference 65535.
    """
    p = np.asarray(proj, dtype=np.float32)

    if not np.all(np.isfinite(p)):
        raise ValueError("Projection data contain NaN or Inf.")

    ratio = p / np.float32(65535.0)

    # Lower bound for numerical stability.
    ratio = np.maximum(ratio, np.float32(1.0 / 65535.0))

    return (-np.log(ratio)).astype(np.float32)
