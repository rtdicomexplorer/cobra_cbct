"""FDK-Rekonstruktion mit ASTRA (GPU, FDK_CUDA)."""
from __future__ import annotations

import numpy as np


def fdk_astra(
    proj: np.ndarray,
    vectors: np.ndarray,
    vol_size_xyz,
    vol_spacing_xyz,
    filter_type: str = "ram-lak",
    gpu_index: int = 0,
) -> np.ndarray:
    """FDK mit `cone_vec`-Geometrie.

    proj:    Linienintegrale [Winkel, v, u] (float32)
    vectors: [Winkel, 12] aus geometry.to_astra_vectors (mm)
    Rückgabe: Volumen [z, y, x] in 1/mm (lineare Schwächungskoeffizienten mu),
              Gitter zentriert um das Isozentrum.
    """
    import astra  # lazy import

    nx, ny, nz = vol_size_xyz
    sx, sy, sz = vol_spacing_xyz
    n_ang, n_v, n_u = proj.shape
    if vectors.shape[0] != n_ang:
        raise ValueError(f"{vectors.shape[0]} Vektoren, aber {n_ang} Projektionen")

    vol_geom = astra.create_vol_geom(
        ny, nx, nz,
        -nx * sx / 2, nx * sx / 2,
        -ny * sy / 2, ny * sy / 2,
        -nz * sz / 2, nz * sz / 2,
    )
    proj_geom = astra.create_proj_geom("cone_vec", n_v, n_u, vectors)

    # ASTRA erwartet [v (Zeilen), Winkel, u (Spalten)]
    data = np.ascontiguousarray(proj.transpose(1, 0, 2), dtype=np.float32)
    proj_id = astra.data3d.create("-proj3d", proj_geom, data)
    rec_id = astra.data3d.create("-vol", vol_geom)
    alg_id = None
    try:
        cfg = astra.astra_dict("FDK_CUDA")
        cfg["ReconstructionDataId"] = rec_id
        cfg["ProjectionDataId"] = proj_id
        cfg["option"] = {"FilterType": filter_type, "GPUindex": gpu_index}
        alg_id = astra.algorithm.create(cfg)
        astra.algorithm.run(alg_id)
        rec = astra.data3d.get(rec_id)
    finally:
        if alg_id is not None:
            astra.algorithm.delete(alg_id)
        astra.data3d.delete([proj_id, rec_id])
    return rec.astype(np.float32)
