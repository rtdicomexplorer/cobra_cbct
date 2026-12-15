import numpy as np

from cobra.geometry import CircularGeometry, to_astra_vectors
from cobra.orient import apply_orientation, find_best_orientation
from cobra.preprocess import bin_projections, displaced_detector_weights, to_line_integrals


def _geo(n=8, off=-112.0):
    z = np.zeros(n)
    return CircularGeometry(
        sid=np.full(n, 1000.0), sdd=np.full(n, 1536.0),
        gantry_deg=np.linspace(0, 360, n, endpoint=False),
        off_x=np.full(n, off), off_y=z.copy(), in_plane_deg=z.copy(),
        out_plane_deg=z.copy(), src_off_x=z.copy(), src_off_y=z.copy(),
    )


def test_vectors_distances():
    geo = _geo()
    v = to_astra_vectors(geo, 0.8, 0.8)
    src, det = v[:, 0:3], v[:, 3:6]
    assert np.allclose(np.linalg.norm(src, axis=1), 1000.0)
    # Abstand Quelle -> Detektormitte = sqrt(SDD^2 + u_iso^2)
    d = np.linalg.norm(det - src, axis=1)
    assert np.allclose(d, np.sqrt(1536.0**2 + 112.0**2))
    assert np.allclose(np.linalg.norm(v[:, 6:9], axis=1), 0.8)


def test_zero_offset_matches_astra_default():
    geo = _geo(off=0.0)
    v = to_astra_vectors(geo, 1.0, 1.0)
    # Winkel 0: Quelle bei (0,-SID,0), Detektor bei (0, SDD-SID, 0), u = x, v = z
    assert np.allclose(v[0], [0, -1000, 0, 0, 536, 0, 1, 0, 0, 0, 0, 1], atol=1e-9)


def test_displaced_weights():
    n_u, du, u_iso = 504, 0.8, -112.13
    w = displaced_detector_weights(n_u, du, u_iso)[0]
    assert w[0] < 1e-3 and abs(w[-1] - 2.0) < 1e-3
    u = (np.arange(n_u) - (n_u - 1) / 2) * du
    t = u - u_iso
    a = min(abs(t[0]), abs(t[-1]))
    sel = np.abs(t) < a - 2 * du
    conj = np.interp(-t[sel], t, w)
    assert np.allclose(w[sel] + conj, 2.0, atol=1e-2)


def test_symmetric_detector_weights_one():
    w = displaced_detector_weights(100, 1.0, 0.0)
    assert np.allclose(w, 1.0)


def test_line_integrals_and_binning():
    I = np.full((2, 8, 8), 1000.0, dtype=np.float32)
    I[:, :, :4] = 1000.0 * np.exp(-1.0)
    p = to_line_integrals(I, "intensity", i0=1000.0)
    assert np.allclose(p[:, :, :4], 1.0, atol=1e-4) and np.allclose(p[:, :, 4:], 0.0, atol=1e-4)
    assert bin_projections(p, 2).shape == (2, 4, 4)


def test_orientation_search_recovers_transform():
    rng = np.random.default_rng(0)
    ref = rng.normal(size=(6, 10, 10)).astype(np.float32)
    t0 = (True, True, False, True)
    rec = apply_orientation(ref, t0)
    t, score, _ = find_best_orientation(rec, ref, stride=1)
    assert np.allclose(apply_orientation(rec, t), ref) and score > 0.999
