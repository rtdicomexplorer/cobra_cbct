
"""FDK pipeline: raw projections -> mu volume."""
from __future__ import annotations

import warnings
from dataclasses import dataclass

import numpy as np

from .geometry import (
    angular_quadrature_weights,
    load_rtk_geometry,
    to_astra_vectors,
)
from .io import CobraCase
from .preprocess import (
    bin_projections,
    displaced_detector_weights,
    extend_displaced_detector,
    inspect_duplicate_projections,
    to_line_integrals,
    elekta_to_line_integrals,
    simulated_to_line_integrals,
)


@dataclass
class FDKConfig:
    simulated: bool = False

    # Projection preprocessing
    proj_bin: int = 1
    vox_factor: int = 1
    proj_mode: str = "intensity"  # intensity | line_integral

    # A002 Elekta reference intensity.
    # For another patient, use that patient's reconstruction.yaml.
    elekta_i0: float | None = 225075.2

    # Optional explicit override for clinical Elekta data.
    i0: float | None = None

    # Legacy generic preprocessing parameters.
    # Not used by the dedicated Elekta/simulated modes.
    i0_mode: str = "global"
    i0_percentile: float = 99.5
    dark: float = 0.0
    scatter_frac: float = 0.0
    line_integral_scale: float = 1.0

    # Reconstruction
    filter_type: str = "ram-lak"
    angular_weights: bool = True
    displaced: bool = True

    # Geometry
    offset_sign: float = 1.0
    angle_sign: float = 1.0
    angle_offset_deg: float = 0.0

    mu_water: float = 0.02

    # Backend
    gpu: int = 0
    backend: str = "cpu"
    curve: dict | None = None        # Korrekturkurve p -> mu_w*q (siehe curve.py)


def reconstruct_fdk(case: CobraCase, cfg: FDKConfig, raw=None):
    """
    Rückgabe:
        mu [z,y,x] in 1/mm,
        size_xyz,
        spacing_xyz,
        origin_xyz

    raw = (proj_array, sitk_image) kann übergeben werden,
    um das Laden der Projektionen zu sparen.
    """

    # ---------------------------------------------------------
    # 1. Load projection data
    # ---------------------------------------------------------
    proj_raw, pimg = (
        raw if raw is not None
        else case.projections(cfg.simulated)
    )

    #detector u and detector v spacing in mm
    du, dv = pimg.GetSpacing()[:2]
    #geometry object from RTK geometry file
    geo = load_rtk_geometry(case.geometry_path())
    n = min(geo.n, proj_raw.shape[0])

    if geo.n != proj_raw.shape[0]:
        warnings.warn(
            f"Geometrie hat {geo.n}, Stapel hat "
            f"{proj_raw.shape[0]} Projektionen. Nutze {n}."
        )

    print("\n============================================")
    print("Projection diagnostics")

    # ---------------------------------------------------------
    # 2. Duplicate projection diagnostics
    # ---------------------------------------------------------
    duplicates = inspect_duplicate_projections(
        proj_raw[:n],
        geo.gantry_deg[:n],
    )

    print("Exact duplicates:", duplicates["exact_duplicates"])
    print(
        "Same angle, different image:",
        duplicates["same_angle_different_image"],
    )

    # ---------------------------------------------------------
    # 3. Angular quadrature
    # ---------------------------------------------------------
    angular_weights, angular_info = angular_quadrature_weights(
        geo.gantry_deg[:n]
    )

    print("\nAngular diagnostics:")
    for key, value in angular_info.items():
        print(f"  {key}: {value}")

    # ---------------------------------------------------------
    # 4. Projection preprocessing
    # ---------------------------------------------------------
    if cfg.dark != 0.0 or cfg.scatter_frac != 0.0:
        raise ValueError(
            "dark and scatter_frac are not supported by the "
            "dedicated COBRA preprocessing modes. Set both to 0."
        )

    if cfg.proj_mode == "line_integral":

        print("\nPreprocessing: input already contains line integrals")

        p = to_line_integrals(
            proj_raw[:n],
            mode="line_integral",
            scale=cfg.line_integral_scale,
        )

    elif cfg.proj_mode == "intensity":

        if cfg.simulated:

            print("\nPreprocessing: COBRA simulated projections")
            print("  Reference intensity I0: 65535")

            p = simulated_to_line_integrals(proj_raw[:n])

        else:

            i0 = cfg.i0 if cfg.i0 is not None else cfg.elekta_i0

            if i0 is None:
                raise ValueError(
                    "No Elekta I0 specified. Set cfg.elekta_i0 "
                    "or cfg.i0 using reconstruction.yaml."
                )

            print("\nPreprocessing: Elekta clinical projections")
            print(f"  Reference intensity I0: {i0:.4f}")

            p = elekta_to_line_integrals(
                proj_raw[:n],
                i0=i0,
            )

    else:
        raise ValueError(
            f"Unknown projection mode: {cfg.proj_mode}"
        )

    print("\nLine-integral statistics:")
    print(f"  Min:  {np.min(p):.6f}")
    print(f"  Max:  {np.max(p):.6f}")
    print(f"  Mean: {np.mean(p):.6f}")
    print(f"  Std:  {np.std(p):.6f}")

    # ---------------------------------------------------------
    # 5. Projection binning
    # Il parametro proj_bin permette di ridurre la risoluzione delle proiezioni per ridurre i tempi di calcolo
    # proj_bin = 1 Non viene effettuato alcun downsampling
    # ---------------------------------------------------------
    if cfg.curve is not None:
        from .curve import apply_curve

        p = apply_curve(p, cfg.curve)
    p = bin_projections(p, cfg.proj_bin)

    du_b = du * cfg.proj_bin
    dv_b = dv * cfg.proj_bin

    # ---------------------------------------------------------
    # 6. Angular weighting
    # Le proiezioni non sono necessariamente equidistanti in termini angolari.
    # La formula FDK richiede un'integrazione rispetto all'angolo:  f(r)=∫ g(r,β)dβ  [0-2π ]
    # Per questo il codice calcola un peso per ogni proiezione.
    # ---------------------------------------------------------

    if cfg.angular_weights:

        uniform_weight = 2.0 * np.pi / n
        s_ang = angular_weights / uniform_weight

        print("\nAngular weighting:")
        print(f"  Uniform weight: {uniform_weight:.8f} rad")
        print(
            f"  Weight sum:     {angular_weights.sum():.8f} rad"
        )
        print(f"  Scale min:      {s_ang.min():.6f}")
        print(f"  Scale max:      {s_ang.max():.6f}")
        print(f"  Scale mean:     {s_ang.mean():.6f}")

        p *= s_ang.astype(np.float32)[:, None, None]

    # ---------------------------------------------------------
    # 7. Displaced detector weighting
    # Il detector non è centrato sull'asse di rotazione: è traslato lateralmente.
    # Il codice applica due operazioni.
    # ---------------------------------------------------------
    if cfg.displaced:
        # 1- Displaced detector weighting
        w = displaced_detector_weights(
            p.shape[2],
            du_b,
            cfg.offset_sign * geo.off_x[:n],
        )

        p *= w[:, None, :]
        # 2- Estensione del detector
        # Un punto fondamentale: il segno dell'offset viene utilizzato sia nel preprocessing Half-Fan sia nella ricostruzione.
        p, u_shift = extend_displaced_detector(
            p,
            du_b,
            float(np.mean(cfg.offset_sign * geo.off_x[:n])),
        )

        print("\nDisplaced detector:")
        print(f"  Extended detector width: {p.shape[2]}")
        print(f"  Detector shift: {u_shift:.4f} mm")

    else:
        u_shift = 0.0

    # ---------------------------------------------------------
    # 8. Reconstruction volume geometry
    # Il codice recupera le dimensioni originali:
    # il volume conserva la risoluzione originale con vox_factor =1;  con vox_factor=2 si ottiene invece un volume dimezzato su ciascun asse, con voxel da 2 mm.
    # ---------------------------------------------------------
    (nx, ny, nz), (sx, sy, sz), origin = case.volume_grid()

    f = cfg.vox_factor

    size = (
        nx // f,
        ny // f,
        nz // f,
    )

    spacing = (
        sx * f,
        sy * f,
        sz * f,
    )

    # ---------------------------------------------------------
    # 9. FDK reconstruction
    # ---------------------------------------------------------
    if cfg.backend == "cpu":

        # -Cosine weighting.
        # Filtro Ram-Lak tramite FFT NumPy.
        # Backprojection accelerata con Numba.
        # Interpolazione bilineare sul detector.


        from .fdk_cpu import fdk_cpu

        mu = fdk_cpu(
            p,
            geo,
            du_b,
            dv_b,
            size,
            spacing,
            cfg.offset_sign,
            cfg.angle_sign,
            cfg.angle_offset_deg,
            cfg.filter_type,
            u_shift=u_shift,
        )

    elif cfg.backend == "astra":
        # - Geometria cone_vec.
        #- Algoritmo FDK_CUDA.
        #-Ricostruzione tramite CUDA.

        from .fdk import fdk_astra

        vec = to_astra_vectors(
            geo,
            du_b,
            dv_b,
            cfg.offset_sign,
            cfg.angle_sign,
            cfg.angle_offset_deg,
            n,
            u_shift,
        )

        mu = fdk_astra(
            p,
            vec,
            size,
            spacing,
            cfg.filter_type,
            cfg.gpu,
        )

    else:
        raise ValueError(
            f"Unknown reconstruction backend: {cfg.backend}"
        )

    # ---------------------------------------------------------
    # 10. Output geometry
    # ---------------------------------------------------------
    out_origin = tuple(
        o + 0.5 * (f - 1) * s
        for o, s in zip(origin, (sx, sy, sz))
    )

    # mu: volume ricostruito in coefficienti di attenuazione.
    # size: dimensioni XYZ.
    # spacing: dimensioni fisiche dei voxels XYZ.
    # out_origin: origine del volume ricostruito.
    return mu, size, spacing, out_origin
