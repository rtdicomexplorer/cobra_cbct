"""FDK-Pipeline: Rohprojektionen -> mu-Volumen."""
from __future__ import annotations

import warnings
from dataclasses import dataclass

import numpy as np

from .geometry import load_rtk_geometry, to_astra_vectors
from .io import CobraCase
from .preprocess import bin_projections, displaced_detector_weights, to_line_integrals


@dataclass
class FDKConfig:
    simulated: bool = False          # projections_simulated.mha statt projections.mha
    proj_bin: int = 1                # Detektor-Binning (Test: 4)
    vox_factor: int = 1              # Voxelgröße = vox_factor * Referenz (Test: 2)
    filter_type: str = "ram-lak"     # ram-lak, shepp-logan, cosine, hamming, hann
    proj_mode: str = "intensity"     # intensity | line_integral
    i0_mode: str = "global"          # global | per_pixel
    i0_percentile: float = 99.5
    line_integral_scale: float = 1.0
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
    if geo.n != proj_raw.shape[0]:
        warnings.warn(f"Geometrie hat {geo.n}, Stapel {proj_raw.shape[0]} Projektionen -> nutze {n}")

    p = to_line_integrals(
        proj_raw[:n], cfg.proj_mode, i0_mode=cfg.i0_mode,
        i0_percentile=cfg.i0_percentile, scale=cfg.line_integral_scale,
    )
    p = bin_projections(p, cfg.proj_bin)
    du_b, dv_b = du * cfg.proj_bin, dv * cfg.proj_bin

    if cfg.displaced:
        w = displaced_detector_weights(p.shape[2], du_b, cfg.offset_sign * geo.off_x[:n])
        p *= w[:, None, :]

    (nx, ny, nz), (sx, sy, sz), origin = case.volume_grid()
    f = cfg.vox_factor
    size = (nx // f, ny // f, nz // f)
    spacing = (sx * f, sy * f, sz * f)
    if cfg.backend == "cpu":
        from .fdk_cpu import fdk_cpu

        mu = fdk_cpu(p, geo, du_b, dv_b, size, spacing, cfg.offset_sign, cfg.angle_sign,
                     cfg.angle_offset_deg, cfg.filter_type)
    elif cfg.backend == "astra":
        from .fdk import fdk_astra

        vec = to_astra_vectors(geo, du_b, dv_b, cfg.offset_sign, cfg.angle_sign, cfg.angle_offset_deg, n)
        mu = fdk_astra(p, vec, size, spacing, cfg.filter_type, cfg.gpu)
    else:
        raise ValueError(f"unbekanntes Backend: {cfg.backend}")

    out_origin = tuple(o + 0.5 * (f - 1) * s for o, s in zip(origin, (sx, sy, sz)))
    return mu, size, spacing, out_origin
