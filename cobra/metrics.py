"""Metriken, HU-Umrechnung und Hilfsfunktionen für Vergleiche."""
from __future__ import annotations

import numpy as np

from .orient import ncc


def mu_to_hu(mu: np.ndarray, mu_water: float = 0.02) -> np.ndarray:
    """mu (1/mm) -> HU. mu_water ist nur ein Startwert (effektive Energie unbekannt);
    danach mit linear_calibration gegen eine Referenz nachkalibrieren."""
    return 1000.0 * (mu - mu_water) / mu_water


def downsample_mean(vol: np.ndarray, f: int) -> np.ndarray:
    if f == 1:
        return vol
    z, y, x = (s // f * f for s in vol.shape)
    v = vol[:z, :y, :x].astype(np.float32)
    return v.reshape(z // f, f, y // f, f, x // f, f).mean(axis=(1, 3, 5))


def mae(a, b, mask=None) -> float:
    d = np.abs(a.astype(np.float64) - b)
    return float(d[mask].mean() if mask is not None else d.mean())


def rmse(a, b, mask=None) -> float:
    d = (a.astype(np.float64) - b) ** 2
    return float(np.sqrt(d[mask].mean() if mask is not None else d.mean()))


def psnr(a, b, mask=None, data_range: float = 2000.0) -> float:
    r = rmse(a, b, mask)
    return float(20 * np.log10(data_range / r)) if r > 0 else float("inf")


def linear_calibration(rec: np.ndarray, ref: np.ndarray, mask=None, max_samples: int = 2_000_000):
    """Fit ref ≈ slope * rec + intercept (robust genug als erste HU-Kalibrierung)."""
    a = rec[mask] if mask is not None else rec.ravel()
    b = ref[mask] if mask is not None else ref.ravel()
    if a.size > max_samples:
        idx = np.random.default_rng(0).choice(a.size, max_samples, replace=False)
        a, b = a[idx], b[idx]
    slope, intercept = np.polyfit(a.astype(np.float64), b.astype(np.float64), 1)
    return float(slope), float(intercept)


def report(rec: np.ndarray, ref: np.ndarray, mask=None) -> dict:
    slope, icpt = linear_calibration(rec, ref, mask)
    cal = slope * rec + icpt
    return {
        "NCC": ncc(rec, ref, mask),
        "MAE_HU": mae(rec, ref, mask),
        "RMSE_HU": rmse(rec, ref, mask),
        "fit_slope": slope,
        "fit_intercept": icpt,
        "MAE_HU_nach_Kalibrierung": mae(cal, ref, mask),
    }


def center_rim_bias(cal, ref, mask, spacing_xy, r_center=50.0, r_rim=(80.0, 140.0), tissue_min=-300.0):
    """Mittlere Differenz (cal - ref) in Gewebe-Voxeln: Zentrum (r < r_center) vs. Randring.

    Beide Werte ~ 0 -> kein Cupping/Shading. Gewebe = ref > tissue_min (Luft ausgeblendet).
    """
    nz, ny, nx = cal.shape
    yy, xx = np.mgrid[0:ny, 0:nx]
    rr = np.hypot((yy - (ny - 1) / 2) * spacing_xy[1], (xx - (nx - 1) / 2) * spacing_xy[0])[None]
    base = ref > tissue_min
    if mask is not None:
        base = base & mask
    d = cal.astype(np.float64) - ref

    def m(sel):
        sel = sel & base
        return float(d[sel].mean()) if sel.sum() > 100 else float("nan")

    return m(rr < r_center), m((rr >= r_rim[0]) & (rr < r_rim[1]))
