"""Validierung des CPU-FDK mit analytischem Kugel-Phantom (Half-Fan-Geometrie wie XVI, gröber)."""
import numpy as np
import pytest

pytest.importorskip("numba")

from cobra.fdk_cpu import fdk_cpu
from cobra.geometry import CircularGeometry, to_astra_vectors
from cobra.preprocess import displaced_detector_weights

MU = 0.02


def _forward_balls(vec, n_v, n_u, balls):
    """Analytische Linienintegrale für Kugeln (c, r, mu) entlang der ASTRA-Strahlen."""
    n = vec.shape[0]
    iu = np.arange(n_u) - 0.5 * (n_u - 1)
    iv = np.arange(n_v) - 0.5 * (n_v - 1)
    out = np.zeros((n, n_v, n_u), dtype=np.float32)
    for k in range(n):
        S, Dc, U, V = vec[k, 0:3], vec[k, 3:6], vec[k, 6:9], vec[k, 9:12]
        P = Dc[None, None, :] + iu[None, None, :, None][0, 0] * 0  # placeholder shape
        P = Dc + iv[:, None, None] * V + iu[None, :, None] * U
        d = P - S
        d /= np.linalg.norm(d, axis=2, keepdims=True)
        for c, r, mu in balls:
            w = np.asarray(c) - S
            proj = (d @ w)[..., None] * d
            dist = np.linalg.norm(w - proj, axis=2)
            chord = 2 * np.sqrt(np.maximum(r**2 - dist**2, 0))
            out[k] += mu * chord
    return out


@pytest.mark.parametrize("offset", [-112.0, 0.0])
def test_ball_phantom(offset):
    n = 180
    z = np.zeros(n)
    geo = CircularGeometry(
        sid=np.full(n, 1000.0), sdd=np.full(n, 1536.0),
        gantry_deg=np.linspace(0, 360, n, endpoint=False),
        off_x=np.full(n, offset), off_y=z.copy(), in_plane_deg=z.copy(),
        out_plane_deg=z.copy(), src_off_x=z.copy(), src_off_y=z.copy(),
    )
    n_u = n_v = 96
    du = dv = 4.2 if offset else 3.0
    vec = to_astra_vectors(geo, du, dv)
    balls = [((0, 0, 0), 60.0, MU), ((30, -20, 10), 15.0, MU)]  # 2. Kugel: Summe = 2*MU
    p = _forward_balls(vec, n_v, n_u, balls)
    if offset:
        p = p * displaced_detector_weights(n_u, du, offset)[:, None, :]
    size, sp = (64, 64, 40), (3.0, 3.0, 3.0)
    vol = fdk_cpu(p, geo, du, dv, size, sp, verbose=False)
    # Mitte der großen Kugel (abseits der kleinen): mu ≈ 0.02
    inner = vol[20 - 6 : 20 + 6, 32 - 6 : 32 + 6, 32 - 12 : 32 - 4]
    assert abs(inner.mean() - MU) < 0.08 * MU, inner.mean()
    # Kleine Kugel bei (x,y,z)=(30,-20,10) mm: Index x=41.5, y=38.2, z=22.8 -> mu ≈ 2*MU
    # (prüft, dass Vorwärtsmodell und Rückprojektion dieselben Achsen/Vorzeichen nutzen)
    small = vol[22:24, 37:40, 40:43].mean()
    assert abs(small - 2 * MU) < 0.15 * MU, small
    # Außerhalb der Kugel ≈ 0
    outer = vol[20, 32, 2:6]
    assert abs(outer.mean()) < 0.1 * MU
