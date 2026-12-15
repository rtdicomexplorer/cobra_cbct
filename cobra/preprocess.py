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
) -> np.ndarray:
    """Rohdaten -> Linienintegrale p = -ln(I / I0).

    mode="intensity":     proj sind Intensitäten (Luft = hoher Wert) -> -ln(I/I0)
    mode="line_integral": proj sind schon Linienintegrale (evtl. skaliert) -> proj * scale

    ACHTUNG: Ob die COBRA-Projektionen Intensitäten oder skalierte Linienintegrale sind,
    muss mit `inspect-proj` geprüft werden (Luft = Maximum -> Intensität).
    """
    p = np.asarray(proj, dtype=np.float32)
    if mode == "line_integral":
        return p * np.float32(scale)
    if mode != "intensity":
        raise ValueError(f"unbekannter mode: {mode}")

    if i0 is None:
        if i0_mode == "global":
            i0 = np.percentile(p[:, ::4, ::4], i0_percentile)
        elif i0_mode == "per_pixel":
            # Experimentell: Luftwert pro Detektorpixel (fängt Bowtie-Profil ab),
            # aber verzerrt, wo der Patient in allen Winkeln im Strahl liegt.
            i0 = np.percentile(p, i0_percentile, axis=0)[None]
        else:
            raise ValueError(f"unbekannter i0_mode: {i0_mode}")
    out = -np.log(np.maximum(p, eps) / np.maximum(i0, eps))
    return np.maximum(out, 0.0).astype(np.float32)  # I > I0 (Rauschen) -> 0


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
