"""Kalibrierung des Messmodells.

  python -m cobra.cli_calib compare-smooth ct_def_masked.mha out/a.mha out/b.mha --sigma 0,2,4
  python -m cobra.cli_calib fit-curve --case DATEN/A/A002 --simulated --orient 1,1,0,0 \\
      --offset-sign -1 --ct ct_def_masked.mha --ref-valid-above -1023 --out curve_sim.json
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from .curve import fit_curve, apply_curve, save_curve
from .forward import forward_project, invert_orientation
from .geometry import load_rtk_geometry, to_astra_vectors
from .io import CobraCase, read_mha
from .metrics import downsample_mean, linear_calibration, mae, report
from .orient import parse_orientation
from .preprocess import bin_projections, to_line_integrals


def _ct_rays(a, case, geo, n, du_b, dv_b, n_u, n_v):
    """Wasseräquivalenter Weg q (mm) und ungültige Weglänge li je Strahl aus dem CT (Vorwärtsprojektion)."""
    # CT -> wasseräquivalente Dichte rho = 1 + HU/1000 und Ungültig-Indikator, im Rekonstruktions-Frame
    ct = read_mha(case.root / a.ct)[0].astype(np.float32)
    f = a.vox_factor
    no_data = ct <= a.ref_valid_above  # -1024: außerhalb des CT-Bereichs (meist Hintergrund/Luft)
    rho = np.clip(1.0 + np.where(no_data, -1000.0, ct) / 1000.0, 0.0, None).astype(np.float32)
    invalid = no_data.astype(np.float32)
    # "Ungültig" heißt: CBCT zeigt hier Gewebe, das CT aber nicht (sonst wäre fast jeder Strahl
    # ungültig, weil er die leeren Ecken außerhalb des kreisrunden CT-Bereichs kreuzt).
    if a.body_ref and case.has(a.body_ref):
        body = (read_mha(case.root / a.body_ref)[0] > a.body_hu).astype(np.float32)
        invalid = invalid * body
        print(f"Körper laut {a.body_ref} (> {a.body_hu:g} HU): {float(body.mean()):.1%} des Volumens; "
              f"davon ohne CT-Daten: {float(invalid.sum() / max(body.sum(), 1)):.2%}")
    if not a.keep_couch and case.has("fov_cbct.mha") and case.has("fov_cbct_nocouch.mha"):
        fov = read_mha(case.root / "fov_cbct.mha")[0] > 0
        nocouch = read_mha(case.root / "fov_cbct_nocouch.mha")[0] > 0
        couch = (fov & ~nocouch).astype(np.float32)  # Liegen-Bereich: im CBCT, nicht (sicher) im CT
        invalid = np.clip(invalid + couch, 0.0, 1.0)
        print(f"Liege: {float(couch.mean()):.1%} des Volumens als ungültig markiert (--keep-couch zum Abschalten)")
    rho, invalid = downsample_mean(rho, f), downsample_mean(invalid, f)
    t = parse_orientation(a.orient)
    rho, invalid = invert_orientation(rho, t), invert_orientation(invalid, t)
    _, (sx, sy, sz), _ = case.volume_grid()
    spacing = (sx * f, sy * f, sz * f)
    print(f"CT-Volumen (Rekonstruktions-Frame): {rho.shape}, Voxel {spacing} mm; ungültig: {float(invalid.mean()):.1%}")

    vec = to_astra_vectors(geo, du_b, dv_b, a.offset_sign, a.angle_sign, a.angle_offset, n)
    print("Vorwärtsprojektion (erster Lauf kompiliert numba) ...", flush=True)
    q, li = forward_project(rho, invalid, vec, n_u, n_v, spacing, step=a.step)
    print(f"q-Bereich {q.min():.1f}..{q.max():.1f} mm Wasseräquivalent")
    return q, li


def cmd_fit_curve(a):
    case = CobraCase(a.case)
    proj, pimg = case.projections(a.simulated)
    du, dv = pimg.GetSpacing()[:2]
    geo = load_rtk_geometry(case.geometry_path())
    n = min(geo.n, proj.shape[0])

    # gemessene Linienintegrale (gleiche Vorverarbeitung wie in der Rekonstruktion), binned
    p = to_line_integrals(proj[:n], "intensity", i0=a.i0, i0_percentile=a.i0_percentile)
    p = bin_projections(p, a.proj_bin)
    du_b, dv_b = du * a.proj_bin, dv * a.proj_bin
    n_v, n_u = p.shape[1], p.shape[2]
    print(f"Projektionen: {p.shape}, p-Bereich {p.min():.2f}..{p.max():.2f}")

    q, li = _ct_rays(a, case, geo, n, du_b, dv_b, n_u, n_v)


    keep = float((li <= a.max_invalid).mean())
    pc = np.percentile(li, [50, 90, 99])
    print(f"Strahlen mit ungültiger Weglänge <= {a.max_invalid:g} mm: {keep:.1%} "
          f"(Perzentile 50/90/99 der ungültigen Weglänge: {pc[0]:.1f} / {pc[1]:.1f} / {pc[2]:.1f} mm)")
    if keep < 0.05:
        print("[warn] sehr wenige gültige Strahlen -> --max-invalid erhöhen oder --keep-couch / --body-ref prüfen")
    curve = fit_curve(p, q, li, mu_water=a.mu_water, i0=a.i0, max_invalid=a.max_invalid)
    save_curve(curve, a.out)
    pg, qg = np.array(curve["p"]), np.array(curve["q"])
    print(f"\nKurve gespeichert: {a.out}  ({curve['n_rays']} Strahlen)")
    print("  p_gemessen -> q_wasseräquiv. [mm] | scheinbares mu_w = p/q  (Soll {:.4f})".format(a.mu_water))
    for pv in (0.25, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5):
        if pv <= pg[-1]:
            qv = float(np.interp(pv, pg, qg))
            print(f"  p={pv:4.2f} -> q={qv:7.1f}   p/q={pv / qv:.4f}" if qv > 0 else f"  p={pv:4.2f} -> q=0")

    if a.png:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        from matplotlib.colors import LogNorm

        sel = np.isfinite(p.ravel()) & (li.ravel() <= a.max_invalid)
        idx = np.flatnonzero(sel)
        idx = np.random.default_rng(0).choice(idx, min(idx.size, 2_000_000), replace=False)
        fig, ax = plt.subplots(figsize=(8, 6))
        ax.hist2d(p.ravel()[idx], q.ravel()[idx], bins=200, norm=LogNorm(), cmap="viridis")
        ax.plot(pg, qg, "r-", lw=2, label="Kurve h(p)")
        pp = np.linspace(0, pg[-1], 50)
        ax.plot(pp, pp / a.mu_water, "w--", label=f"ideal q = p / {a.mu_water}")
        ax.set_xlabel("gemessen p = -ln(I/I0)"); ax.set_ylabel("q aus CT [mm Wasseräquivalent]")
        ax.legend(); fig.tight_layout(); fig.savefig(a.png, dpi=110)
        print(f"Plot: {a.png}")


def _smooth(arr, sigma_vox):
    """Gaußglättung (SimpleITK, rekursiv) in Voxeln; sigma 0 = keine."""
    if sigma_vox <= 0:
        return arr
    import SimpleITK as sitk

    img = sitk.GetImageFromArray(np.ascontiguousarray(arr, dtype=np.float32))
    img.SetSpacing((1.0, 1.0, 1.0))  # Sigma in Voxeln
    return sitk.GetArrayFromImage(sitk.SmoothingRecursiveGaussian(img, float(sigma_vox)))


def cmd_compare_smooth(a):
    """Mehrere Rekonstruktionen gegen EINE Referenz, bei mehreren Glättungsstärken.

    Zweck: Rauschen (verschwindet bei Glättung) von niederfrequentem Fehler (bleibt) trennen.
    """
    ref = read_mha(a.ref)[0].astype(np.float32)
    mask = ref > a.valid_above if a.valid_above is not None else np.ones(ref.shape, bool)
    if a.mask:
        mask = mask & (read_mha(a.mask)[0] > 0)
    if a.ref_min is not None:
        mask = mask & (ref > a.ref_min)  # z. B. -300: nur Gewebe/Knochen, Luft ausgeblendet
    if a.ref_max is not None:
        mask = mask & (ref < a.ref_max)
    if a.z_range:
        z0, z1 = (int(v) for v in a.z_range.split(","))
        zm = np.zeros(ref.shape[0], bool); zm[z0:z1] = True
        mask = mask & zm[:, None, None]  # z. B. 132,264 = nur obere Hälfte (Hold-out)
    sigmas = [float(v) for v in a.sigma.split(",")]
    ref_s = {sg: _smooth(ref, sg) for sg in sigmas}
    print(f"Referenz: {a.ref}   (Maske: {float(mask.mean()):.1%} der Voxel)")
    print(f"{'Datei':40s} {'sigma':>6} {'NCC':>7} {'MAE_kal':>8} {'slope':>6} {'icpt':>7} {'MAE_roh':>8} {'Bias_roh':>9}")
    for path in a.files:
        x = read_mha(path)[0].astype(np.float32)
        if x.shape != ref.shape:
            print(f"{Path(path).name:40s} Form {x.shape} != {ref.shape}, übersprungen")
            continue
        for sg in sigmas:
            xs_ = _smooth(x, sg)
            r = report(xs_, ref_s[sg], mask)
            raw = mae(xs_, ref_s[sg], mask)
            bias = float((xs_[mask] - ref_s[sg][mask]).mean())
            print(f"{Path(path).name[:40]:40s} {sg:6.1f} {r['NCC']:7.4f} {r['MAE_HU_nach_Kalibrierung']:8.1f} "
                  f"{r['fit_slope']:6.3f} {r['fit_intercept']:7.1f} {raw:8.1f} {bias:9.1f}", flush=True)


def cmd_residual_map(a):
    """Wo sitzt der systematische Restfehler? Karte + Radial-, z- und HU-abhängige Profile (nur Gewebe)."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ref, rimg = read_mha(a.ref)
    x = read_mha(a.recon)[0].astype(np.float32)
    ref = ref.astype(np.float32)
    sp = rimg.GetSpacing()
    mask = (ref > a.valid_above) & (ref > a.ref_min)
    if a.ref_max is not None:
        mask &= ref < a.ref_max
    if a.mask:
        mask &= read_mha(a.mask)[0] > 0
    xs, rs = _smooth(x, a.sigma), _smooth(ref, a.sigma)
    core = _smooth(mask.astype(np.float32), a.sigma) > 0.95  # Innenbereich, ohne Randmischung mit Luft/Knochen
    slope, icpt = linear_calibration(xs, rs, core)
    xc = slope * xs + icpt
    res = xc - rs
    print(f"Gewebe-Innenbereich: {float(core.mean()):.1%} der Voxel; Kalibrierung: recon' = {slope:.3f} * recon + {icpt:.1f}")
    print(f"Residuum (geglättet, sigma={a.sigma:g}): Mittel {res[core].mean():.1f} HU, Std {res[core].std():.1f} HU, "
          f"|Res| 95%-Perzentil {np.percentile(np.abs(res[core]), 95):.1f} HU")

    nz, ny, nx = ref.shape
    idx = np.flatnonzero(core.ravel())
    min_cnt = max(50, int(0.0005 * idx.size))  # Mindestanzahl Voxel je Bin
    zz, yy, xx = np.unravel_index(idx, core.shape)
    rv = res.ravel()[idx]
    rr = np.hypot((yy - (ny - 1) / 2) * sp[1], (xx - (nx - 1) / 2) * sp[0])

    # radial
    rb = np.arange(0, rr.max() + a.r_step, a.r_step)
    bi = np.clip(np.digitize(rr, rb) - 1, 0, len(rb) - 2)
    cnt = np.bincount(bi, minlength=len(rb) - 1)
    rmean = np.bincount(bi, weights=rv, minlength=len(rb) - 1) / np.maximum(cnt, 1)
    rcen = 0.5 * (rb[:-1] + rb[1:])
    ok_r = cnt > min_cnt
    # z
    zc = np.bincount(zz, minlength=nz)
    zmean = np.bincount(zz, weights=rv, minlength=nz) / np.maximum(zc, 1)
    ok_z = zc > min_cnt
    # HU-abhängig: mittleres (kalibriertes) Recon-HU je Referenz-HU-Bin
    rsv, xcv = rs.ravel()[idx], xc.ravel()[idx]
    hb = np.linspace(max(a.ref_min, rsv.min()), min(rsv.max(), a.hu_max), 25)
    hi = np.clip(np.digitize(rsv, hb) - 1, 0, len(hb) - 2)
    hc = np.bincount(hi, minlength=len(hb) - 1)
    hmean = np.bincount(hi, weights=xcv, minlength=len(hb) - 1) / np.maximum(hc, 1)
    hcen = 0.5 * (hb[:-1] + hb[1:])
    ok_h = hc > min_cnt

    def at(vals, centers, ok, lo, hi_):
        sel = ok & (centers >= lo) & (centers < hi_)
        return float(np.mean(vals[sel])) if sel.any() else float("nan")

    print(f"Radial (mittleres Residuum): r<50 mm {at(rmean, rcen, ok_r, 0, 50):.1f} | 50-100 {at(rmean, rcen, ok_r, 50, 100):.1f} | "
          f"100-150 {at(rmean, rcen, ok_r, 100, 150):.1f} | >150 {at(rmean, rcen, ok_r, 150, 1e9):.1f} HU")
    zi = np.arange(nz)
    print(f"z: unteres Fünftel {at(zmean, zi, ok_z, 0, nz * 0.2):.1f} | Mitte {at(zmean, zi, ok_z, nz * 0.4, nz * 0.6):.1f} | "
          f"oberes Fünftel {at(zmean, zi, ok_z, nz * 0.8, nz + 1):.1f} HU")
    print("HU-abhängig (Recon-HU minus Referenz-HU je Referenz-Bereich):")
    for lo, hi_ in ((-300, -50), (-50, 50), (50, 150), (150, 400), (400, 800), (800, 1500)):
        v = at(hmean - hcen, hcen, ok_h, lo, hi_)
        if not np.isnan(v):
            print(f"   Referenz {lo:5d}..{hi_:5d} HU: {v:7.1f} HU")

    fig, ax = plt.subplots(2, 3, figsize=(16, 9.5))
    cm = plt.get_cmap("seismic").copy()
    cm.set_bad("white")
    resm = np.where(core, res, np.nan)
    for k, (name, sl, asp) in enumerate([
        ("axial", resm[nz // 2], 1.0), ("koronal", resm[:, ny // 2, :], sp[2] / sp[0]),
        ("sagittal", resm[:, :, nx // 2], sp[2] / sp[1])]):
        im = ax[0, k].imshow(sl, vmin=-a.vrange, vmax=a.vrange, cmap=cm, aspect=asp,
                             origin="upper" if name == "axial" else "lower")
        ax[0, k].set_title(f"Residuum (Recon - Ref), {name}, nur Gewebe"); ax[0, k].axis("off")
        fig.colorbar(im, ax=ax[0, k], fraction=0.046)
    ax[1, 0].plot(rcen[ok_r], rmean[ok_r], "o-"); ax[1, 0].axhline(0, color="k", lw=0.5)
    ax[1, 0].set_title("mittleres Residuum vs. Radius"); ax[1, 0].set_xlabel("Radius [mm]"); ax[1, 0].set_ylabel("HU")
    ax[1, 1].plot(zi[ok_z], zmean[ok_z]); ax[1, 1].axhline(0, color="k", lw=0.5)
    ax[1, 1].set_title("mittleres Residuum vs. z-Schicht"); ax[1, 1].set_xlabel("Schicht"); ax[1, 1].set_ylabel("HU")
    ax[1, 2].plot(hcen[ok_h], hmean[ok_h], "o-", label="Recon (kalibriert)")
    ax[1, 2].plot(hcen[ok_h], hcen[ok_h], "k--", lw=0.8, label="ideal")
    ax[1, 2].set_title("Recon-HU vs. Referenz-HU"); ax[1, 2].set_xlabel("Referenz HU"); ax[1, 2].set_ylabel("Recon HU"); ax[1, 2].legend()
    out = Path(a.out); out.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout(); fig.savefig(out, dpi=100)
    print(f"Plot: {out}")


def _pav(y, w):
    """Pool-Adjacent-Violators: monoton steigende gewichtete Regression."""
    vals, wts, cnt = [], [], []
    for yi, wi in zip(y, w):
        vals.append(float(yi)); wts.append(float(wi)); cnt.append(1)
        while len(vals) > 1 and vals[-2] > vals[-1]:
            v2, w2, c2 = vals.pop(), wts.pop(), cnt.pop()
            v1, w1, c1 = vals.pop(), wts.pop(), cnt.pop()
            vals.append((v1 * w1 + v2 * w2) / (w1 + w2)); wts.append(w1 + w2); cnt.append(c1 + c2)
    return np.repeat(vals, cnt)


def fit_hu_lut(xs, rs, mask, n_bins=60, min_count=None, q_lo=0.1, q_hi=99.9):
    """Monotone Abbildung recon-HU -> Referenz-HU (E[ref | recon], isotone), aus geglätteten Volumen."""
    x, r = xs[mask], rs[mask]
    if x.size < 1000:
        raise ValueError(f"zu wenige Voxel zum Fitten der LUT: {x.size}")
    if min_count is None:
        min_count = max(50, int(0.3 * x.size / n_bins))  # Perzentil-Bins sind gleich gefüllt
    edges = np.unique(np.percentile(x, np.linspace(q_lo, q_hi, n_bins + 1)))
    bi = np.clip(np.digitize(x, edges) - 1, 0, len(edges) - 2)
    cnt = np.bincount(bi, minlength=len(edges) - 1)
    xm = np.bincount(bi, weights=x, minlength=len(edges) - 1) / np.maximum(cnt, 1)
    rm = np.bincount(bi, weights=r, minlength=len(edges) - 1) / np.maximum(cnt, 1)
    ok = cnt >= min_count
    xm, rm, cnt = xm[ok], rm[ok], cnt[ok]
    if len(xm) < 3:
        raise ValueError("LUT: weniger als 3 gültige Stützstellen")
    ym = _pav(rm, cnt)
    return {"x": xm.tolist(), "y": ym.tolist()}


def fit_hu_lut_inverse(xs, rs, mask, bin_width=25.0, min_count=None, hi_q=99.95, ref_min=-300.0):
    """Antwortkurve richtig herum: je Referenz-HU-Bin E[recon | ref] (die Referenz trägt keinen
    Fehler -> keine Regressionsverdünnung), monoton gemacht und dann zu recon -> ref invertiert.
    Deckt dadurch den ganzen Referenz-Bereich (auch Knochen) ab; Weichgewebe-Kontrast bleibt erhalten."""
    sel = mask & (rs > ref_min) if ref_min is not None else mask  # nur Gewebe: Luft ist nicht eindeutig
    x, r = xs[sel], rs[sel]
    if x.size < 1000:
        raise ValueError(f"zu wenige Voxel zum Fitten der LUT: {x.size}")
    lo, hi = float(r.min()), float(np.percentile(r, hi_q))
    edges = np.arange(np.floor(lo / bin_width) * bin_width, hi + bin_width, bin_width)
    bi = np.clip(np.digitize(r, edges) - 1, 0, len(edges) - 2)
    cnt = np.bincount(bi, minlength=len(edges) - 1)
    rm = np.bincount(bi, weights=r, minlength=len(edges) - 1) / np.maximum(cnt, 1)
    xm = np.bincount(bi, weights=x, minlength=len(edges) - 1) / np.maximum(cnt, 1)
    if min_count is None:
        min_count = max(50, int(0.0002 * x.size))
    ok = cnt >= min_count
    rm, xm, cnt = rm[ok], xm[ok], cnt[ok]
    if len(rm) < 3:
        raise ValueError("LUT: weniger als 3 gültige Stützstellen")
    xm = _pav(xm, cnt)                      # recon als Funktion der Referenz: nicht fallend
    keep = np.concatenate(([True], np.diff(xm) > 1e-6))  # Plateaus entfernen (nicht invertierbar)
    xg, yg = xm[keep], rm[keep]
    if ref_min is not None and xg[0] > -1000.0:
        # Luft-Anker: unterhalb des Fit-Bereichs linear zwischen (-1000, -1000) und dem ersten Knoten
        xg, yg = np.concatenate(([-1000.0], xg)), np.concatenate(([-1000.0], yg))
    return {"x": xg.tolist(), "y": yg.tolist(), "mode": "inverse"}


def smooth_lut(lut, sigma_hu=30.0, step=5.0):
    """Glättet die Abbildung entlang der HU-Achse (Gauß, ungerade Spiegelung an den Rändern, damit
    lineare Trends erhalten bleiben) und macht sie danach wieder monoton."""
    xg, yg = np.asarray(lut["x"], float), np.asarray(lut["y"], float)
    if sigma_hu <= 0:
        return lut
    g = np.arange(xg[0], xg[-1] + step, step)
    y = np.interp(g, xg, yg)
    k = int(np.ceil(3 * sigma_hu / step))
    w = np.exp(-0.5 * (np.arange(-k, k + 1) * step / sigma_hu) ** 2)
    w /= w.sum()
    left = 2 * y[0] - y[1:k + 1][::-1]
    right = 2 * y[-1] - y[-k - 1:-1][::-1]
    ys = np.convolve(np.concatenate([left, y, right]), w, mode="valid")
    ys = np.maximum.accumulate(ys)
    out = dict(lut)
    out["x"], out["y"] = g.tolist(), ys.tolist()
    return out


def _end_slope(xg, yg, lo=True, k=4, smin=0.5, smax=4.0):
    sl = slice(0, k) if lo else slice(-k, None)
    xx, yy = xg[sl], yg[sl]
    sv = (yy[-1] - yy[0]) / max(xx[-1] - xx[0], 1e-6)
    return float(np.clip(sv, smin, smax))


def apply_hu_lut(arr, lut, lo=-1024.0, hi=3071.0):
    xg, yg = np.asarray(lut["x"], dtype=np.float64), np.asarray(lut["y"], dtype=np.float64)
    a = np.asarray(arr, dtype=np.float64)
    out = np.interp(a, xg, yg)
    out = np.where(a < xg[0], yg[0] + _end_slope(xg, yg, True) * (a - xg[0]), out)
    out = np.where(a > xg[-1], yg[-1] + _end_slope(xg, yg, False) * (a - xg[-1]), out)
    return np.clip(out, lo, hi).astype(np.float32)


def cmd_fit_hu_lut(a):
    import json

    print(f"[1/4] lade {a.ref} und {a.recon} ...", flush=True)
    ref = read_mha(a.ref)[0].astype(np.float32)
    x = read_mha(a.recon)[0].astype(np.float32)
    if x.shape != ref.shape:
        raise SystemExit(f"Formen verschieden: Referenz {ref.shape}, Recon {x.shape}")
    if not np.isfinite(x).all():
        raise SystemExit("Recon enthält NaN/Inf")
    mask = ref > a.valid_above
    if a.z_range:
        z0, z1 = (int(v) for v in a.z_range.split(","))
        zm = np.zeros(ref.shape[0], bool); zm[z0:z1] = True
        mask = mask & zm[:, None, None]
    print(f"[2/4] glätte (sigma={a.sigma:g}) ...", flush=True)
    xs, rs = _smooth(x, a.sigma), _smooth(ref, a.sigma)
    core = _smooth(mask.astype(np.float32), a.sigma) > 0.95
    print(f"[3/4] fitte LUT auf {int(core.sum())} Voxeln ...", flush=True)
    lut = fit_hu_lut_inverse(xs, rs, core, ref_min=a.fit_ref_min) if a.mode == "inverse" else fit_hu_lut(xs, rs, core)
    lut = smooth_lut(lut, a.smooth_hu)
    lut["mode"] = a.mode
    print("[4/4] schreibe LUT ...", flush=True)
    with open(a.out, "w", encoding="utf-8") as f:
        json.dump(lut, f, indent=1)
    xg, yg = np.array(lut["x"]), np.array(lut["y"])
    print(f"LUT gespeichert: {a.out}  ({len(xg)} Stützstellen, gefittet auf {float(core.mean()):.1%} der Voxel)")
    print(f"  Modus: {a.mode}; Definitionsbereich recon-HU: {xg[0]:.0f} .. {xg[-1]:.0f} (außerhalb wird linear extrapoliert)")
    print("  recon-HU -> LUT-HU  (Steigung dy/dx lokal)")
    for v in (-950, -800, -500, -200, -50, 0, 50, 150, 300, 500, 800, 1100):
        if xg[0] <= v <= xg[-1]:
            d = 20.0
            sl = (np.interp(v + d, xg, yg) - np.interp(v - d, xg, yg)) / (2 * d)
            print(f"  {v:6d} -> {float(np.interp(v, xg, yg)):8.1f}   ({sl:4.2f})")
    if a.png:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots(figsize=(6, 5))
        ax.plot(xg, yg, "o-", label="LUT"); ax.plot(xg, xg, "k--", lw=0.8, label="identisch")
        ax.set_xlabel("recon HU"); ax.set_ylabel("Referenz-HU (erwartet)"); ax.legend(); fig.tight_layout(); fig.savefig(a.png, dpi=100)


def cmd_apply_hu_lut(a):
    import json

    import SimpleITK as sitk

    if a.clip_only:
        x, img = read_mha(a.recon)
        out = np.clip(x.astype(np.float32), -1024.0, 3071.0)
        print("nur Abschneiden auf [-1024, 3071] (keine LUT)")
    else:
        if not a.lut:
            raise SystemExit("--lut fehlt (oder --clip-only für reines Abschneiden)")
        if not Path(a.lut).exists():
            raise SystemExit(f"LUT-Datei '{a.lut}' nicht gefunden. Zuerst fit-hu-lut ausführen und prüfen, ob es "
                             f"ohne Fehlermeldung durchlief (Arbeitsordner: {Path.cwd()}).")
        x, img = read_mha(a.recon)
        with open(a.lut, "r", encoding="utf-8") as f:
            lut = json.load(f)
        out = apply_hu_lut(x, lut)
    im = sitk.GetImageFromArray(out)
    im.CopyInformation(img)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    sitk.WriteImage(im, str(a.out), useCompression=True)
    print(f"gespeichert: {a.out}")


def cmd_fit_scatter(a):
    """Erklärt ein glattes Kernel-Streumodell die Daten? Fit (c, sigma) auf Simulation + CT.

    Für jedes (c, sigma): I_prim = I - c*G_sigma*I; Regression von ln(I_prim) auf q und q^2
    (q^2 = Strahlaufhärtung/Nichtlinearität). Kenngröße: Reststreuung der Regression in ln-Einheiten.
    """
    from .scatter import gaussian_blur_stack

    case = CobraCase(a.case)
    proj, pimg = case.projections(a.simulated)
    du, dv = pimg.GetSpacing()[:2]
    geo = load_rtk_geometry(case.geometry_path())
    n = min(geo.n, proj.shape[0])
    raw = proj[:n]
    sat_val = np.iinfo(raw.dtype).max if raw.dtype.kind in "ui" else np.inf
    I = bin_projections(raw.astype(np.float32), a.proj_bin)
    sat = bin_projections((raw >= sat_val).astype(np.float32), a.proj_bin) > 0  # irgendein Teilpixel gesättigt
    du_b, dv_b = du * a.proj_bin, dv * a.proj_bin
    n_v, n_u = I.shape[1], I.shape[2]
    q, li = _ct_rays(a, case, geo, n, du_b, dv_b, n_u, n_v)

    valid = (li <= a.max_invalid) & ~sat & (I > 1.0)
    idx = np.flatnonzero(valid.ravel())
    print(f"gültige, ungesättigte Strahlen: {idx.size} ({idx.size / valid.size:.1%})")
    if idx.size < 10000:
        raise SystemExit("zu wenige gültige Strahlen")
    idx = np.random.default_rng(0).choice(idx, min(idx.size, a.n_rays), replace=False)
    qs = q.ravel()[idx].astype(np.float64) / 100.0  # in 10 cm
    Xd = np.stack([np.ones_like(qs), qs, qs**2], axis=1)
    Iv = I.ravel()[idx].astype(np.float64)

    sigmas = [float(v) for v in a.sigmas.split(",")]
    cs = [float(v) for v in a.cs.split(",")]
    offsets = [float(v) for v in a.offsets.split(",")]

    def fit_model(s0, c, B):
        """Gewichtete Regression ln(I - s0 - c*B) ~ 1 + q + q^2; Gewicht = Poisson (Ip^2/I)."""
        Ip = Iv - s0 - c * B
        ok = Ip > 10.0
        if ok.sum() < 1000:
            return None
        y = np.log(Ip[ok])
        w = np.sqrt(Ip[ok] ** 2 / Iv[ok])
        coef, *_ = np.linalg.lstsq(Xd[ok] * w[:, None], y * w, rcond=None)
        r = y - Xd[ok] @ coef
        return {"zrms": float(np.sqrt(np.mean((r * w) ** 2))), "rms": float(np.sqrt(np.mean(r ** 2))),
                "frac": float(ok.mean()), "coef": coef}

    print("\n[1] Konstanter Sockel (Dunkelwert/Streuboden), ohne Kernel:")
    print(f"{'Sockel':>7} {'z-RMS':>8} {'RMS(ln)':>8} {'genutzt':>8} {'ln I0':>7} {'mu1':>8} {'mu2':>8}")
    base = None
    best_off = None
    for s0 in offsets:
        r = fit_model(s0, 0.0, 0.0)
        if r is None:
            continue
        if s0 == 0.0:
            base = r
        print(f"{s0:7.0f} {r['zrms']:8.3f} {r['rms']:8.4f} {r['frac']:8.1%} {r['coef'][0]:7.3f} "
              f"{-r['coef'][1] / 100:8.4f} {-r['coef'][2] / 1e4:8.5f}", flush=True)
        if best_off is None or r["zrms"] < best_off[1]["zrms"]:
            best_off = (s0, r)
    s0b, rb = best_off
    print(f"-> bester reiner Sockel: {s0b:.0f}  (z-RMS {rb['zrms']:.3f}" +
          (f" gegen {base['zrms']:.3f} ohne Sockel)" if base else ")"))

    print(f"\n[2] Gemeinsame Suche Sockel x Kernel (c, sigma); 1 px = {du_b:.1f} mm. Beste 10 Kombinationen:")
    Bs = {sg: gaussian_blur_stack(I, sg).ravel()[idx].astype(np.float64) for sg in sigmas}
    cand = []
    for s0 in offsets:
        for sg in sigmas:
            for c in cs:
                if c == 0.0:
                    continue
                r = fit_model(s0, c, Bs[sg])
                if r is not None:
                    cand.append((r["zrms"], s0, sg, c, r))
    cand.sort(key=lambda t: t[0])
    print(f"{'Sockel':>7} {'sigma[px]':>9} {'sigma[mm]':>9} {'c':>6} {'z-RMS':>8} {'RMS(ln)':>8} {'ln I0':>7} {'mu1':>8}")
    for z, s0, sg, c, r in cand[:10]:
        print(f"{s0:7.0f} {sg:9.1f} {sg * du_b:9.0f} {c:6.2f} {z:8.3f} {r['rms']:8.4f} {r['coef'][0]:7.3f} {-r['coef'][1] / 100:8.4f}")
    if cand and cand[0][0] < rb["zrms"]:
        z, s0b, sg, c, rbest = cand[0]
    else:
        sg, c, rbest = 0.0, 0.0, rb
    print(f"\nErgebnis: Sockel={s0b:.0f}, Kernel c={c:g} sigma={sg:g} px, z-RMS={rbest['zrms']:.3f}, "
          f"I0_prim={np.exp(rbest['coef'][0]):.0f}, mu1={-rbest['coef'][1] / 100:.4f}")
    if base is not None:
        print(f"z-RMS: ohne alles {base['zrms']:.3f} -> bester reiner Sockel {rb['zrms']:.3f} -> bestes Gesamtmodell {rbest['zrms']:.3f}")
    rms = rbest["rms"]; coef = rbest["coef"]; base_rms = base["rms"] if base else None
    import json

    with open(a.out, "w", encoding="utf-8") as f:
        json.dump({"offset": s0b, "c": c, "sigma_px": sg * a.proj_bin, "bin": a.proj_bin,
                   "i0": float(np.exp(coef[0])), "zrms": rbest["zrms"],
                   "zrms_no_model": None if base is None else base["zrms"]}, f, indent=1)
    print(f"gespeichert: {a.out}  (sigma_px in Pixeln der Rohdaten)")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("fit-curve", help="Korrekturkurve aus CT + Projektionen lernen")
    p.add_argument("--case", required=True)
    p.add_argument("--simulated", action="store_true")
    p.add_argument("--ct", default="ct_def_masked.mha")
    p.add_argument("--ref-valid-above", type=float, default=-1023.0)
    p.add_argument("--orient", required=True, help="wie bei fdk, z. B. 1,1,0,0")
    p.add_argument("--offset-sign", type=float, default=1.0, choices=[1.0, -1.0])
    p.add_argument("--angle-sign", type=float, default=1.0, choices=[1.0, -1.0])
    p.add_argument("--angle-offset", type=float, default=0.0)
    p.add_argument("--proj-bin", type=int, default=4)
    p.add_argument("--vox-factor", type=int, default=2)
    p.add_argument("--i0", type=float, default=None)
    p.add_argument("--i0-percentile", type=float, default=99.5)
    p.add_argument("--mu-water", type=float, default=0.0192)
    p.add_argument("--step", type=float, default=2.0, help="Schrittweite des Ray-Marching (mm)")
    p.add_argument("--body-ref", default="cbct_rtk.mha", help="Volumen zur Körpererkennung (Gewebe > --body-hu); '' = aus")
    p.add_argument("--body-hu", type=float, default=-500.0)
    p.add_argument("--keep-couch", action="store_true", help="Liegen-Bereich (fov - fov_nocouch) NICHT ausschließen")
    p.add_argument("--max-invalid", type=float, default=2.0, help="Strahlen mit mehr ungültiger Weglänge (mm) werden ignoriert")
    p.add_argument("--out", default="curve.json")
    p.add_argument("--png", default="curve.png")
    p.set_defaults(fn=cmd_fit_curve)
    q = sub.add_parser("compare-smooth", help="Rekonstruktionen bei mehreren Glättungsstärken gegen eine Referenz")
    q.add_argument("ref", help="Referenz, z. B. ct_def_masked.mha")
    q.add_argument("files", nargs="+", help="Rekonstruktionen (gleiche Form wie die Referenz)")
    q.add_argument("--sigma", default="0,2,4", help="Glättung in Voxeln, kommagetrennt (0 = keine)")
    q.add_argument("--valid-above", type=float, default=-1023.0)
    q.add_argument("--mask", default=None, help="zusätzliche Maske, z. B. fov_cbct_nocouch.mha")
    q.add_argument("--ref-min", type=float, default=None, help="nur Voxel mit Referenz > Wert (z. B. -300 = ohne Luft)")
    q.add_argument("--ref-max", type=float, default=None, help="nur Voxel mit Referenz < Wert (z. B. 150 = Weichgewebe ohne Knochen)")
    q.add_argument("--z-range", default=None, help="nur Schichten z0,z1 (Hold-out-Auswertung)")
    q.set_defaults(fn=cmd_compare_smooth)
    r = sub.add_parser("residual-map", help="Karte/Profile des systematischen Restfehlers im Gewebe")
    r.add_argument("ref"); r.add_argument("recon")
    r.add_argument("--sigma", type=float, default=3.0, help="Glättung in Voxeln (Rauschen ausblenden)")
    r.add_argument("--ref-min", type=float, default=-300.0)
    r.add_argument("--ref-max", type=float, default=None)
    r.add_argument("--hu-max", type=float, default=1500.0)
    r.add_argument("--valid-above", type=float, default=-1023.0)
    r.add_argument("--mask", default=None)
    r.add_argument("--r-step", type=float, default=10.0)
    r.add_argument("--vrange", type=float, default=100.0, help="Farbskala +- HU")
    r.add_argument("--out", default="out/residual.png")
    r.set_defaults(fn=cmd_residual_map)
    f1 = sub.add_parser("fit-hu-lut", help="monotone HU-Abbildung recon -> Referenz lernen (Bild-Domäne)")
    f1.add_argument("ref"); f1.add_argument("recon")
    f1.add_argument("--out", default="hu_lut.json"); f1.add_argument("--png", default="hu_lut.png")
    f1.add_argument("--sigma", type=float, default=3.0)
    f1.add_argument("--mode", choices=["inverse", "forward"], default="inverse",
                    help="inverse = E[recon|ref] invertiert (Standard, erhält Kontrast); forward = E[ref|recon] (verdünnt)")
    f1.add_argument("--fit-ref-min", type=float, default=-300.0,
                    help="inverse: nur Referenz > Wert fitten (Gewebe); darunter linear zum Luft-Anker (-1000,-1000)")
    f1.add_argument("--smooth-hu", type=float, default=30.0, help="Glättung der Kurve in HU (0 = aus)")
    f1.add_argument("--valid-above", type=float, default=-1023.0)
    f1.add_argument("--z-range", default=None, help="nur Schichten z0,z1 zum Fitten (Rest = Hold-out)")
    f1.set_defaults(fn=cmd_fit_hu_lut)
    f2 = sub.add_parser("apply-hu-lut", help="HU-Abbildung auf eine Rekonstruktion anwenden")
    f2.add_argument("recon"); f2.add_argument("--lut", default=None); f2.add_argument("--out", required=True)
    f2.add_argument("--clip-only", action="store_true", help="keine LUT, nur auf [-1024, 3071] abschneiden (Vergleichsbasis)")
    f2.set_defaults(fn=cmd_apply_hu_lut)
    sc = sub.add_parser("fit-scatter", help="Kernel-Streumodell (c, sigma) auf Simulation + CT fitten")
    sc.add_argument("--case", required=True)
    sc.add_argument("--simulated", action="store_true")
    sc.add_argument("--ct", default="ct_def_masked.mha")
    sc.add_argument("--ref-valid-above", type=float, default=-1023.0)
    sc.add_argument("--orient", required=True)
    sc.add_argument("--offset-sign", type=float, default=1.0, choices=[1.0, -1.0])
    sc.add_argument("--angle-sign", type=float, default=1.0, choices=[1.0, -1.0])
    sc.add_argument("--angle-offset", type=float, default=0.0)
    sc.add_argument("--proj-bin", type=int, default=4)
    sc.add_argument("--vox-factor", type=int, default=2)
    sc.add_argument("--step", type=float, default=2.0)
    sc.add_argument("--max-invalid", type=float, default=2.0)
    sc.add_argument("--body-ref", default="cbct_rtk.mha")
    sc.add_argument("--body-hu", type=float, default=-500.0)
    sc.add_argument("--keep-couch", action="store_true")
    sc.add_argument("--sigmas", default="3,6,12,24", help="Kernelbreite in binned Pixeln")
    sc.add_argument("--cs", default="0,0.05,0.1,0.15,0.2,0.3", help="Streuanteile c")
    sc.add_argument("--offsets", default="0,200,400,500,600,800,1000,1300,1600", help="konstante Sockel (Intensitäten)")
    sc.add_argument("--n-rays", type=int, default=600000)
    sc.add_argument("--out", default="scatter_model.json")
    sc.set_defaults(fn=cmd_fit_scatter)
    args = ap.parse_args()
    args.fn(args)


if __name__ == "__main__":
    main()
