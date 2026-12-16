"""FDK auf der CPU (NumPy-FFT-Filter + Numba-Rückprojektion), ohne ASTRA/GPU.

Gleiche Geometrie-Konvention wie geometry.to_astra_vectors, d. h. Ergebnisse (und die per
`scan` gefundenen Vorzeichen) sind später auf das GPU-Backend übertragbar.

Formeln (R = SID, D = SDD, du = Detektor-Pixelgröße, t/s = Detektorkoordinaten relativ zur
Isozentrums-Projektion):
  1) Cosinus-Gewichtung:  p_w = p * D / sqrt(D^2 + t^2 + s^2)
  2) Rampenfilter entlang u: Q = (D / (R du)) * conv(g, p_w),  g = diskreter Ram-Lak-Kern
  3) Rückprojektion: f(r) = 0.5 * dbeta * sum_beta (R/U)^2 * Q(u*, v*),  U = R - r.e_src
(Faktor 0.5 für 360°; die Half-Fan-Gewichte aus preprocess.py enthalten den Faktor 2.)
"""
from __future__ import annotations

import numpy as np

try:
    from numba import njit, prange

    HAVE_NUMBA = True
except ImportError:  # pragma: no cover
    HAVE_NUMBA = False


def _window(x: np.ndarray, filter_type: str) -> np.ndarray:
    """x = |Frequenz| / Nyquist in [0, 1]."""
    ft = filter_type.lower()
    if ft in ("ram-lak", "ramp", "ramlak"):
        return np.ones_like(x)
    if ft == "shepp-logan":
        return np.sinc(x / 2.0)
    if ft == "cosine":
        return np.cos(0.5 * np.pi * x)
    if ft == "hamming":
        return 0.54 + 0.46 * np.cos(np.pi * x)
    if ft == "hann":
        return 0.5 * (1.0 + np.cos(np.pi * x))
    raise ValueError(f"unbekannter Filter: {filter_type}")


def ramp_filter_response(n_u: int, filter_type: str = "ram-lak"):
    """rfft-Frequenzgang des diskreten Ram-Lak-Kerns (Kak & Slaney) + Fenster."""
    n_pad = 1 << int(np.ceil(np.log2(2 * n_u - 1)))
    n = np.concatenate([np.arange(0, n_pad // 2 + 1), np.arange(-(n_pad // 2 - 1), 0)])
    g = np.zeros(n_pad)
    g[n == 0] = 0.25
    odd = (n % 2) != 0
    g[odd] = -1.0 / (np.pi**2 * n[odd].astype(np.float64) ** 2)
    h = np.real(np.fft.fft(g))
    x = np.abs(np.fft.fftfreq(n_pad)) / 0.5
    h = h * _window(x, filter_type)
    return n_pad, h[: n_pad // 2 + 1]


if HAVE_NUMBA:

    @njit(parallel=True, fastmath=True, cache=True)
    def _backproject(Q, cos_t, sin_t, R, D, u_iso, v_iso, du, dv, xs, ys, zs):
        nang, nv, nu = Q.shape
        nz, ny, nx = zs.size, ys.size, xs.size
        cu = 0.5 * (nu - 1)
        cv = 0.5 * (nv - 1)
        vol = np.zeros((nz, ny, nx), dtype=np.float32)
        for iz in prange(nz):
            z = zs[iz]
            for k in range(nang):
                c = cos_t[k]
                s = sin_t[k]
                Rk = R[k]
                Dk = D[k]
                uk = u_iso[k]
                vk = v_iso[k]
                for iy in range(ny):
                    y = ys[iy]
                    for ix in range(nx):
                        x = xs[ix]
                        a = x * c + y * s
                        depth = Rk - (x * s - y * c)
                        m = Dk / depth
                        uu = (a * m + uk) / du + cu
                        vv = (z * m + vk) / dv + cv
                        i0 = int(np.floor(uu))
                        j0 = int(np.floor(vv))
                        if i0 < 0 or j0 < 0 or i0 >= nu - 1 or j0 >= nv - 1:
                            continue
                        fu = uu - i0
                        fv = vv - j0
                        val = (
                            (1 - fv) * ((1 - fu) * Q[k, j0, i0] + fu * Q[k, j0, i0 + 1])
                            + fv * ((1 - fu) * Q[k, j0 + 1, i0] + fu * Q[k, j0 + 1, i0 + 1])
                        )
                        w = Rk / depth
                        vol[iz, iy, ix] += w * w * val
        return vol


def fdk_cpu(
    proj: np.ndarray,
    geo,
    du: float,
    dv: float,
    vol_size_xyz,
    vol_spacing_xyz,
    offset_sign: float = 1.0,
    angle_sign: float = 1.0,
    angle_offset_deg: float = 0.0,
    filter_type: str = "ram-lak",
    verbose: bool = True,
    u_shift: float = 0.0,
) -> np.ndarray:
    """FDK auf der CPU. proj: [Winkel, v, u] Linienintegrale (ggf. schon Half-Fan-gewichtet).

    Rückgabe: Volumen [z, y, x] in 1/mm. y-Achse wie in ASTRA (Zeile 0 = größtes y,
    ASTRA-Konvention nach bestem Wissen; bei Abweichung hilft --orient auto).
    """
    if not HAVE_NUMBA:
        raise ImportError("numba fehlt: `pip install numba` (CPU-Rückprojektion).")

    n, nv, nu = proj.shape
    nx, ny, nz = vol_size_xyz
    sx, sy, sz = vol_spacing_xyz

    ang = np.deg2rad(angle_sign * geo.gantry_deg[:n] + angle_offset_deg)
    R = geo.sid[:n].astype(np.float64)
    D = geo.sdd[:n].astype(np.float64)
    u_iso = offset_sign * geo.off_x[:n].astype(np.float64) - u_shift
    v_iso = offset_sign * geo.off_y[:n].astype(np.float64)

    # 1) Cosinus-Gewichtung + 2) Filter, projektionsweise (spart Speicher)
    n_pad, H = ramp_filter_response(nu, filter_type)
    uc = (np.arange(nu) - 0.5 * (nu - 1)) * du
    vc = (np.arange(nv) - 0.5 * (nv - 1)) * dv
    Q = np.empty((n, nv, nu), dtype=np.float32)
    for k in range(n):
        t = uc[None, :] - u_iso[k]
        s = vc[:, None] - v_iso[k]
        pw = proj[k] * (D[k] / np.sqrt(D[k] ** 2 + t**2 + s**2))
        F = np.fft.rfft(pw, n=n_pad, axis=1) * H[None, :]
        Q[k] = np.fft.irfft(F, n=n_pad, axis=1)[:, :nu] * (D[k] / (R[k] * du))
        if verbose and (k % 50 == 0):
            print(f"  Filter {k + 1}/{n}", flush=True)

    # 3) Rückprojektion
    xs = (np.arange(nx) - 0.5 * (nx - 1)) * sx
    ys = (0.5 * (ny - 1) - np.arange(ny)) * sy  # ASTRA: Zeile 0 = größtes y
    zs = (np.arange(nz) - 0.5 * (nz - 1)) * sz
    if verbose:
        print("  Rückprojektion (erster Lauf kompiliert numba, dauert kurz) ...", flush=True)
    vol = _backproject(Q, np.cos(ang), np.sin(ang), R, D, u_iso, v_iso,
                       float(du), float(dv), xs, ys, zs)
    dbeta = 2.0 * np.pi / n
    return (0.5 * dbeta * vol).astype(np.float32)
