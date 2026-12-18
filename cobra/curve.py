"""Datengetriebene Korrekturkurve p_gemessen -> wasseräquivalenter Pfad q (Skatter/Aufhärtung/I0).

Idee: Aus einem CT (Wahrheit) wird q = ∫ (1 + HU/1000) dl entlang jedes Strahls berechnet
(Weglänge in Wasseräquivalent, mm). Gemessen ist p = -ln(I/I0). Bei idealer monochromatischer
Messung gilt p = mu_w * q. Streuung und Strahlaufhärtung machen die Beziehung nichtlinear;
die Kurve h mit q ≈ h(p) (monoton) lernt das direkt aus den Daten. Danach gilt
p_korr = mu_w * h(p) -> Rekonstruktion in 1/mm, HU = 1000 (mu - mu_w) / mu_w.
"""
from __future__ import annotations

import json

import numpy as np


def fit_curve(p, q, l_invalid, mu_water=0.0192, i0=None, max_invalid=2.0, n_bins=60,
              min_count=300, p_hi_quantile=99.95):
    p = np.asarray(p, dtype=np.float64).ravel()
    q = np.asarray(q, dtype=np.float64).ravel()
    li = np.asarray(l_invalid, dtype=np.float64).ravel()
    sel = np.isfinite(p) & np.isfinite(q) & (li <= max_invalid)
    p, q = p[sel], q[sel]
    if p.size < 10 * min_count:
        raise ValueError(f"zu wenige gültige Strahlen: {p.size} (max_invalid={max_invalid} mm) - siehe Ausgabe der Perzentile, ggf. --max-invalid erhöhen")
    p_hi = np.percentile(p, p_hi_quantile)
    edges = np.linspace(0.0, p_hi, n_bins + 1)
    idx = np.clip(np.digitize(p, edges) - 1, 0, n_bins - 1)
    order = np.argsort(idx, kind="stable")
    ps, qs, ids = p[order], q[order], idx[order]
    bounds = np.searchsorted(ids, np.arange(n_bins + 1))
    pc, qc = [], []
    for b in range(n_bins):
        lo, hi = bounds[b], bounds[b + 1]
        if hi - lo >= min_count:
            pc.append(np.median(ps[lo:hi]))
            qc.append(np.median(qs[lo:hi]))
    pc, qc = np.array(pc), np.maximum.accumulate(np.array(qc))  # monoton
    if len(qc) >= 5:  # leichte Glättung (Innenpunkte)
        qc[1:-1] = np.convolve(qc, np.ones(3) / 3, mode="same")[1:-1]
        qc = np.maximum.accumulate(qc)
    pc[0], qc[0] = 0.0, 0.0  # h(0) = 0 (Luft)
    return {"p": pc.tolist(), "q": qc.tolist(), "mu_water": float(mu_water),
            "i0": None if i0 is None else float(i0), "n_rays": int(p.size)}


def apply_curve(p: np.ndarray, curve: dict) -> np.ndarray:
    """p [n, v, u] -> mu_w * h(p), projektionsweise (spart Speicher)."""
    pg = np.asarray(curve["p"], dtype=np.float64)
    qg = np.asarray(curve["q"], dtype=np.float64)
    mw = float(curve["mu_water"])
    slope = (qg[-1] - qg[-2]) / (pg[-1] - pg[-2])
    out = np.empty(p.shape, dtype=np.float32)
    for k in range(p.shape[0]):
        x = p[k].astype(np.float64)
        y = np.interp(x, pg, qg)
        hi = x > pg[-1]
        if hi.any():
            y[hi] = qg[-1] + slope * (x[hi] - pg[-1])
        out[k] = mw * y
    return out


def save_curve(curve: dict, path):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(curve, f, indent=1)


def load_curve(path) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def curve_from_args(a):
    """Lädt --curve (falls gesetzt) und übernimmt mu_water und i0 aus der Kurve."""
    path = getattr(a, "curve", None)
    if not path:
        return None
    c = load_curve(path)
    a.mu_water = c["mu_water"]
    if getattr(a, "i0", None) is None and c.get("i0") is not None:
        a.i0 = c["i0"]
    return c
