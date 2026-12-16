"""FDK-Pipeline: Rohprojektionen -> mu-Volumen."""
from __future__ import annotations

import warnings
from dataclasses import dataclass

import numpy as np

from .geometry import angular_quadrature_weights,load_rtk_geometry, to_astra_vectors
from .io import CobraCase
from .preprocess import bin_projections, displaced_detector_weights, extend_displaced_detector,inspect_duplicate_projections, to_line_integrals


@dataclass
class FDKConfig:
    simulated: bool = False          # projections_simulated.mha statt projections.mha
    proj_bin: int = 1                # Detektor-Binning (Test: 4)
    vox_factor: int = 1              # Voxelgröße = vox_factor * Referenz (Test: 2)
    filter_type: str = "ram-lak"     # ram-lak, shepp-logan, cosine, hamming, hann
    proj_mode: str = "intensity"     # intensity | line_integral
    i0_mode: str = "global"          # global | per_pixel
    i0_percentile: float = 99.5
    dark: float = 0.0                # Dunkelwert-Offset der Intensitäten
    scatter_frac: float = 0.0        # uniformes Streustrahlungs-Modell (siehe preprocess)
    i0: float | None = None          # expliziter Luftwert I0 (None = Perzentil der Daten)
    line_integral_scale: float = 1.0
    angular_weights: bool = True     # Winkelabstände berücksichtigen (ungleichmäßige Winkel)
    displaced: bool = True           # Redundanz-Gewichte für Half-Fan
    offset_sign: float = 1.0
    angle_sign: float = 1.0
    angle_offset_deg: float = 0.0
    mu_water: float = 0.02
    gpu: int = 0
    backend: str = "cpu"             # cpu (numba) | astra (GPU)


def reconstruct_fdk(case: CobraCase, cfg: FDKConfig, raw=None):
    """Rückgabe: (mu [z,y,x] in 1/mm, size_xyz, spacing_xyz, origin_xyz) im ASTRA-Frame.

    raw = (proj_array, sitk_image) kann übergeben werden, um das Laden zu sparen (scan).
    """
    proj_raw, pimg = raw if raw is not None else case.projections(cfg.simulated)
    du, dv = pimg.GetSpacing()[:2]

    geo = load_rtk_geometry(case.geometry_path())
    n = min(geo.n, proj_raw.shape[0])

    #check for duplicates and angular quadrature weights
    duplicates = inspect_duplicate_projections(
        proj_raw[:n],
        geo.gantry_deg[:n],
    )

    print("\n ============================================")
    print("\nProjection diagnostics:")
    print("  Exact duplicates:", duplicates["exact_duplicates"])
    print(
        "  Same angle, different image:",
        duplicates["same_angle_different_image"],
    )
    
    angular_weights, angular_info = angular_quadrature_weights(
        geo.gantry_deg[:n]
    )
    print("\n ============================================")
    print("\nAngular diagnostics:")
    for key, value in angular_info.items():
        print(f"  {key}: {value}")

    print("\n ============================================")
    if geo.n != proj_raw.shape[0]:
        warnings.warn(f"Geometrie hat {geo.n}, Stapel {proj_raw.shape[0]} Projektionen -> nutze {n}")

    p = to_line_integrals(
        proj_raw[:n], cfg.proj_mode, i0_mode=cfg.i0_mode,
        i0_percentile=cfg.i0_percentile, scale=cfg.line_integral_scale, dark=cfg.dark,
        scatter_frac=cfg.scatter_frac, i0=cfg.i0,
    )
    p = bin_projections(p, cfg.proj_bin)
    du_b, dv_b = du * cfg.proj_bin, dv * cfg.proj_bin

    if cfg.angular_weights:
        # Acquisition-order angular quadrature weights.
        # angular_weights is in radians and sums to 2*pi.
        # Normalize relative to uniform angular sampling so that
        # the existing FDK normalization remains unchanged.
        uniform_weight = 2.0 * np.pi / n
        s_ang = angular_weights / uniform_weight

        print("\nAngular weighting:")
        print(f"  Uniform weight: {uniform_weight:.8f} rad")
        print(f"  Weight sum:     {angular_weights.sum():.8f} rad")
        print(f"  Scale min:      {s_ang.min():.6f}")
        print(f"  Scale max:      {s_ang.max():.6f}")
        print(f"  Scale mean:     {s_ang.mean():.6f}")

        p *= s_ang.astype(np.float32)[:, None, None]

    if cfg.displaced:
        w = displaced_detector_weights(p.shape[2], du_b, cfg.offset_sign * geo.off_x[:n])
        p *= w[:, None, :]
        # Detektor auf der kurzen Seite erweitern (nötig für exakte Half-Fan-Rekonstruktion)
        p, u_shift = extend_displaced_detector(p, du_b, float(np.mean(cfg.offset_sign * geo.off_x[:n])))
    else:
        u_shift = 0.0

    (nx, ny, nz), (sx, sy, sz), origin = case.volume_grid()
    f = cfg.vox_factor
    size = (nx // f, ny // f, nz // f)
    spacing = (sx * f, sy * f, sz * f)
    if cfg.backend == "cpu":
        from .fdk_cpu import fdk_cpu

        mu = fdk_cpu(p, geo, du_b, dv_b, size, spacing, cfg.offset_sign, cfg.angle_sign,
                     cfg.angle_offset_deg, cfg.filter_type, u_shift=u_shift)
    elif cfg.backend == "astra":
        from .fdk import fdk_astra

        vec = to_astra_vectors(geo, du_b, dv_b, cfg.offset_sign, cfg.angle_sign, cfg.angle_offset_deg, n, u_shift)
        mu = fdk_astra(p, vec, size, spacing, cfg.filter_type, cfg.gpu)
    else:
        raise ValueError(f"unbekanntes Backend: {cfg.backend}")

    out_origin = tuple(o + 0.5 * (f - 1) * s for o, s in zip(origin, (sx, sy, sz)))
    return mu, size, spacing, out_origin
