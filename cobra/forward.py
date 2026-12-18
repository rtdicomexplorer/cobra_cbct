"""CPU-Vorwärtsprojektion (Ray-Marching, Numba) für ein Volumen im Rekonstruktions-Frame.

Nutzt dieselbe Geometrie wie `geometry.to_astra_vectors` und dieselbe Achsenkonvention wie
`fdk_cpu` (x: Spalte, y: Zeile mit abnehmendem y, z: Schicht; Volumen um das Isozentrum zentriert).
Zweck: aus einem CT (bekannte Wahrheit) die "wahren" Linienintegrale berechnen und mit den
gemessenen vergleichen (Kalibrierung des Messmodells).
"""
from __future__ import annotations

import numpy as np

try:
    from numba import njit, prange

    HAVE_NUMBA = True
except ImportError:  # pragma: no cover
    HAVE_NUMBA = False


def invert_orientation(vol: np.ndarray, t) -> np.ndarray:
    """Inverse von orient.apply_orientation (Referenz-Gitter -> Rekonstruktions-Frame)."""
    tr, fz, fy, fx = t
    axes = [ax for ax, f in zip((0, 1, 2), (fz, fy, fx)) if f]
    out = np.flip(vol, axis=axes) if axes else vol
    return out.transpose(0, 2, 1) if tr else out


if HAVE_NUMBA:

    @njit(cache=True, fastmath=True)
    def _tri(v, iz, iy, ix, wz, wy, wx):
        c00 = v[iz, iy, ix] * (1 - wx) + v[iz, iy, ix + 1] * wx
        c01 = v[iz, iy + 1, ix] * (1 - wx) + v[iz, iy + 1, ix + 1] * wx
        c10 = v[iz + 1, iy, ix] * (1 - wx) + v[iz + 1, iy, ix + 1] * wx
        c11 = v[iz + 1, iy + 1, ix] * (1 - wx) + v[iz + 1, iy + 1, ix + 1] * wx
        return (c00 * (1 - wy) + c01 * wy) * (1 - wz) + (c10 * (1 - wy) + c11 * wy) * wz

    @njit(parallel=True, fastmath=True, cache=True)
    def _forward(vol, ind, src, det, uvec, vvec, nu, nv, step, sx, sy, sz):
        nang = src.shape[0]
        nz, ny, nx = vol.shape
        q = np.zeros((nang, nv, nu), dtype=np.float32)
        li = np.zeros((nang, nv, nu), dtype=np.float32)
        hx = 0.5 * nx * sx
        hy = 0.5 * ny * sy
        hz = 0.5 * nz * sz
        for idx in prange(nang * nv):
            k = idx // nv
            j = idx - k * nv
            ox = src[k, 0]
            oy = src[k, 1]
            oz = src[k, 2]
            for i in range(nu):
                a = i - 0.5 * (nu - 1)
                b = j - 0.5 * (nv - 1)
                dx = det[k, 0] + a * uvec[k, 0] + b * vvec[k, 0] - ox
                dy = det[k, 1] + a * uvec[k, 1] + b * vvec[k, 1] - oy
                dz = det[k, 2] + a * uvec[k, 2] + b * vvec[k, 2] - oz
                L = np.sqrt(dx * dx + dy * dy + dz * dz)
                dx /= L
                dy /= L
                dz /= L
                t0 = 0.0
                t1 = L
                ok = True
                if abs(dx) < 1e-12:
                    if ox < -hx or ox > hx:
                        ok = False
                else:
                    ta = (-hx - ox) / dx
                    tb = (hx - ox) / dx
                    if ta > tb:
                        ta, tb = tb, ta
                    t0 = max(t0, ta)
                    t1 = min(t1, tb)
                if abs(dy) < 1e-12:
                    if oy < -hy or oy > hy:
                        ok = False
                else:
                    ta = (-hy - oy) / dy
                    tb = (hy - oy) / dy
                    if ta > tb:
                        ta, tb = tb, ta
                    t0 = max(t0, ta)
                    t1 = min(t1, tb)
                if abs(dz) < 1e-12:
                    if oz < -hz or oz > hz:
                        ok = False
                else:
                    ta = (-hz - oz) / dz
                    tb = (hz - oz) / dz
                    if ta > tb:
                        ta, tb = tb, ta
                    t0 = max(t0, ta)
                    t1 = min(t1, tb)
                if (not ok) or t1 <= t0:
                    continue
                ns = int((t1 - t0) / step)
                acc = 0.0
                acci = 0.0
                for s in range(ns):
                    t = t0 + (s + 0.5) * step
                    fx = (ox + dx * t) / sx + 0.5 * (nx - 1)
                    fy = 0.5 * (ny - 1) - (oy + dy * t) / sy
                    fz = (oz + dz * t) / sz + 0.5 * (nz - 1)
                    ix = int(np.floor(fx))
                    iy = int(np.floor(fy))
                    iz = int(np.floor(fz))
                    if ix < 0 or iy < 0 or iz < 0 or ix >= nx - 1 or iy >= ny - 1 or iz >= nz - 1:
                        continue
                    wx = fx - ix
                    wy = fy - iy
                    wz = fz - iz
                    acc += _tri(vol, iz, iy, ix, wz, wy, wx)
                    acci += _tri(ind, iz, iy, ix, wz, wy, wx)
                q[k, j, i] = acc * step
                li[k, j, i] = acci * step
        return q, li


def forward_project(vol, ind, vectors, n_u, n_v, spacing_xyz, step=2.0):
    """Linienintegrale von `vol` (und `ind`) entlang der ASTRA-Vektoren.

    vol, ind: [z, y, x] float32; vectors: [n, 12]; Rückgabe: (q, l_ind) je [n, n_v, n_u].
    """
    if not HAVE_NUMBA:
        raise ImportError("numba fehlt: pip install numba")
    v = np.ascontiguousarray(vectors, dtype=np.float64)
    return _forward(
        np.ascontiguousarray(vol, dtype=np.float32), np.ascontiguousarray(ind, dtype=np.float32),
        np.ascontiguousarray(v[:, 0:3]), np.ascontiguousarray(v[:, 3:6]),
        np.ascontiguousarray(v[:, 6:9]), np.ascontiguousarray(v[:, 9:12]),
        int(n_u), int(n_v), float(step), *(float(s) for s in spacing_xyz),
    )
