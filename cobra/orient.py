"""Achsen-Orientierung: Flips/Transposition zwischen ASTRA-Frame und Referenzgitter.

Die Vorzeichen-Konventionen (Drehsinn, v-Richtung) sind nicht a priori bekannt.
Statt zu raten, probieren wir alle 16 Varianten (Transposition xy x Flips z/y/x)
und wählen die mit der höchsten Korrelation zur Referenz (cbct_rtk.mha).
"""
from __future__ import annotations

from itertools import product

import numpy as np

IDENTITY = (False, False, False, False)  # (transpose_xy, flip_z, flip_y, flip_x)


def apply_orientation(vol: np.ndarray, t) -> np.ndarray:
    tr, fz, fy, fx = t
    out = vol.transpose(0, 2, 1) if tr else vol
    axes = [ax for ax, f in zip((0, 1, 2), (fz, fy, fx)) if f]
    return np.flip(out, axis=axes) if axes else out


def parse_orientation(s: str):
    """'0,1,0,0' -> (False, True, False, False)"""
    parts = [bool(int(x)) for x in s.split(",")]
    if len(parts) != 4:
        raise ValueError("Orientierung: vier Werte 'transpose,flip_z,flip_y,flip_x', z.B. 0,1,0,0")
    return tuple(parts)


def ncc(a: np.ndarray, b: np.ndarray, mask=None) -> float:
    if mask is not None:
        a, b = a[mask], b[mask]
    a = a.astype(np.float64).ravel()
    b = b.astype(np.float64).ravel()
    a -= a.mean()
    b -= b.mean()
    d = np.sqrt((a * a).sum() * (b * b).sum())
    return float((a * b).sum() / d) if d > 0 else 0.0


def find_best_orientation(rec: np.ndarray, ref: np.ndarray, mask=None, stride: int = 2):
    """Probiert alle 16 Orientierungen. Rückgabe: (beste t, bester NCC, Tabelle)."""
    sl = (slice(None, None, stride),) * 3
    ref_s = ref[sl]
    mask_s = mask[sl] if mask is not None else None
    table = []
    for tr, fz, fy, fx in product((False, True), repeat=4):
        t = (tr, fz, fy, fx)
        cand = apply_orientation(rec, t)
        if cand.shape != ref.shape:
            continue
        table.append((t, ncc(cand[sl], ref_s, mask_s)))
    if not table:
        raise ValueError("Keine Orientierung mit passender Form (rec vs. ref)")
    table.sort(key=lambda x: -x[1])
    return table[0][0], table[0][1], table
