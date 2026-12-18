"""Kernelbasiertes Streustrahlungsmodell (Detektor-Domäne).

Modell: gemessen I = I_prim + S, mit S = c * (G_sigma * I)  (breite Gauß-Unschärfe der gemessenen
Intensität auf dem Detektor). Streuung ist glatt und folgt grob dem übertragenen Signal, anders als
das uniforme Modell (--scatter-frac), das die Strahlen über den ganzen Detektor gleich behandelt.
Primär: I_prim = I - S;  p = -ln(I_prim / I0_prim).
"""
from __future__ import annotations

import numpy as np


def gaussian_blur_stack(I: np.ndarray, sigma_px: float) -> np.ndarray:
    """2D-Gauß-Unschärfe jeder Projektion [n, v, u] per FFT (Kanten-Padding)."""
    n, nv, nu = I.shape
    if sigma_px <= 0:
        return I.astype(np.float32)
    pad = int(np.ceil(3.0 * sigma_px))
    Nv, Nu = nv + 2 * pad, nu + 2 * pad
    fv = np.fft.fftfreq(Nv)[:, None]
    fu = np.fft.rfftfreq(Nu)[None, :]
    H = np.exp(-2.0 * np.pi**2 * sigma_px**2 * (fv**2 + fu**2))
    out = np.empty((n, nv, nu), dtype=np.float32)
    for k in range(n):
        x = np.pad(I[k].astype(np.float64), pad, mode="edge")
        y = np.fft.irfft2(np.fft.rfft2(x) * H, s=(Nv, Nu))
        out[k] = y[pad:pad + nv, pad:pad + nu]
    return out


def scatter_estimate(I: np.ndarray, c: float, sigma_px: float) -> np.ndarray:
    """S = c * G_sigma * I."""
    return np.float32(c) * gaussian_blur_stack(I, sigma_px)


def scatter_line_integrals(raw: np.ndarray, model: dict, eps: float = 1.0) -> np.ndarray:
    """Rohintensitäten [n, v, u] (uint16) -> Linienintegrale mit Streukorrektur.

    model: {"c", "sigma_px" (in Pixeln der Rohdaten), "bin" (Binning für die Streuschätzung), "i0"}.
    Gesättigte Pixel (Maximum des Datentyps) = Luft -> p = 0.
    """
    I = np.asarray(raw, dtype=np.float32)
    f = int(model.get("bin", 4))
    n, nv, nu = I.shape
    v2, u2 = nv // f, nu // f
    Ib = I[:, : v2 * f, : u2 * f].reshape(n, v2, f, u2, f).mean(axis=(2, 4))
    Sb = scatter_estimate(Ib, model["c"], model["sigma_px"] / f)
    S = np.repeat(np.repeat(Sb, f, axis=1), f, axis=2)  # S ist glatt -> Wiederholen genügt
    S = np.pad(S, ((0, 0), (0, nv - S.shape[1]), (0, nu - S.shape[2])), mode="edge")
    p = -np.log(np.maximum(I - S, eps) / float(model["i0"]))
    p = np.maximum(p, 0.0).astype(np.float32)
    r = np.asarray(raw)
    if r.dtype.kind in "ui":
        p[r >= np.iinfo(r.dtype).max] = 0.0
    return p
