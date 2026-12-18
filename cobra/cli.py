"""Kommandozeile.

  python -m cobra.cli inspect-proj --case DATEN/fall01
  python -m cobra.cli scan         --case DATEN/fall01
  python -m cobra.cli fdk          --case DATEN/fall01 --out out/fdk.mha
  python -m cobra.cli compare      a.mha b.mha --mask fov_cbct.mha
  python -m cobra.cli slices       out/fdk.mha cbct_rtk.mha --mask fov_cbct.mha
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from .geometry import first_projection_tags, load_rtk_geometry
from .io import CobraCase, read_mha, write_volume
from .metrics import center_rim_bias, downsample_mean, mu_to_hu, report
from .orient import IDENTITY, apply_orientation, find_best_orientation, parse_orientation
from .pipeline import FDKConfig, reconstruct_fdk


def _add_cfg_args(p):
    p.add_argument("--case", required=True, help="Fall-Ordner")
    p.add_argument("--simulated", action="store_true", help="projections_simulated.mha nutzen")
    p.add_argument("--proj-bin", type=int, default=1)
    p.add_argument("--vox-factor", type=int, default=1)
    p.add_argument("--filter", dest="filter_type", default="ram-lak")
    p.add_argument("--proj-mode", choices=["intensity", "line_integral"], default="intensity")
    p.add_argument("--i0-mode", choices=["global", "per_pixel"], default="global")
    p.add_argument("--i0-percentile", type=float, default=99.5)
    p.add_argument("--dark", type=float, default=0.0, help="Dunkelwert-Offset, wird vor -ln von den Intensitäten abgezogen")
    p.add_argument("--curve", default=None, help="Korrekturkurve (JSON aus cli_calib fit-curve); setzt mu_water und i0")
    p.add_argument("--i0", type=float, default=None, help="expliziter Luftwert I0 (z. B. 80000; Standard: aus den Daten)")
    p.add_argument("--scatter-frac", type=float, default=0.0, help="uniformes Scatter-Modell: S_k = frac * mean(I_k) (z. B. 0.05)")
    p.add_argument("--hu-a", type=float, default=None, help="HU = a*mu + b (statt mu_water-Formel)")
    p.add_argument("--hu-b", type=float, default=None)
    p.add_argument("--li-scale", type=float, default=1.0, help="Skalierung bei proj-mode=line_integral")
    p.add_argument("--no-angular-weights", action="store_true", help="Winkelgewichtung (ungleichmäßige Winkel) abschalten")
    p.add_argument("--no-displaced", action="store_true", help="Half-Fan-Gewichte abschalten")
    p.add_argument("--offset-sign", type=float, default=1.0, choices=[1.0, -1.0])
    p.add_argument("--angle-sign", type=float, default=1.0, choices=[1.0, -1.0])
    p.add_argument("--angle-offset", type=float, default=0.0)
    p.add_argument("--mu-water", type=float, default=0.02)
    p.add_argument("--gpu", type=int, default=0)
    p.add_argument("--backend", choices=["cpu", "astra"], default="cpu", help="cpu = numba (Standard), astra = GPU")


def _to_hu(mu, a):
    if a.hu_a is not None:
        return a.hu_a * mu + (a.hu_b or 0.0)
    return mu_to_hu(mu, a.mu_water)


def _cfg(a) -> FDKConfig:
    from .curve import curve_from_args

    curve = curve_from_args(a)
    return FDKConfig(
        simulated=a.simulated, proj_bin=a.proj_bin, vox_factor=a.vox_factor,
        filter_type=a.filter_type, proj_mode=a.proj_mode, i0_mode=a.i0_mode,
        i0_percentile=a.i0_percentile, dark=a.dark, scatter_frac=a.scatter_frac, i0=a.i0, curve=curve, line_integral_scale=a.li_scale,
        displaced=not a.no_displaced, angular_weights=not a.no_angular_weights, offset_sign=a.offset_sign, angle_sign=a.angle_sign,
        angle_offset_deg=a.angle_offset, mu_water=a.mu_water, gpu=a.gpu, backend=a.backend,
    )


def _load_ref(case: CobraCase, f: int, ref_name: str = "cbct_rtk.mha", valid_above=None):
    ref = mask = None
    if case.has(ref_name):
        ref = downsample_mean(read_mha(case.root / ref_name)[0].astype(np.float32), f)
    if case.has("fov_cbct.mha"):
        m = downsample_mean((read_mha(case.root / "fov_cbct.mha")[0] > 0).astype(np.float32), f)
        mask = m > 0.5
    if ref is not None and valid_above is not None:
        valid = ref > valid_above  # z. B. ct_def_masked: -1024 = außerhalb des CT-Bereichs
        mask = valid if mask is None else (mask & valid)
    return ref, mask


def cmd_inspect_proj(a):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    case = CobraCase(a.case)
    proj, img = case.projections(a.simulated)
    print(f"Projektionen: shape[Winkel,v,u]={proj.shape} dtype={proj.dtype} spacing={img.GetSpacing()}")
    pc = np.percentile(proj[:, ::4, ::4], [0.1, 1, 50, 99, 99.9])
    print(f"min={proj.min()} max={proj.max()} mean={proj.mean():.1f}")
    print(f"Perzentile 0.1/1/50/99/99.9: {pc}")
    print(f"Anteil ==0: {(proj == 0).mean():.4f}   Anteil ==max: {(proj == proj.max()).mean():.4f}")
    lo = int(proj.min() // 100 * 100)
    cnt, _ = np.histogram(proj[:, ::2, ::2], bins=np.arange(lo, lo + 3100, 100))
    print("Untere Werte (Dunkelwert-Check; scharfe Kante/Plateau nahe dem Minimum = Offset):")
    print("  " + "  ".join(f"{lo + 100 * i}:{c}" for i, c in enumerate(cnt[:16])))
    print(f"  Perzentile 0.001/0.01: {np.percentile(proj[:, ::2, ::2], [0.001, 0.01])}")
    print("Hinweis: Luft = Maximum -> Intensitäten (proj-mode=intensity); "
          "Luft ~ 0 und Patient hoch -> Linienintegrale (proj-mode=line_integral).")

    geo = load_rtk_geometry(case.geometry_path())
    print(f"\nGeometrie: n={geo.n} SID={geo.sid[0]} SDD={geo.sdd[0]}")
    print(f"Winkel {geo.gantry_deg[0]:.2f} .. {geo.gantry_deg[-1]:.2f} (min {geo.gantry_deg.min():.2f}, max {geo.gantry_deg.max():.2f})")
    print(f"ProjectionOffsetX: min {geo.off_x.min():.3f} max {geo.off_x.max():.3f} | "
          f"ProjectionOffsetY: min {geo.off_y.min():.3f} max {geo.off_y.max():.3f}")
    print(f"Tags der ersten <Projection>: {first_projection_tags(case.geometry_path())}")

    fig, ax = plt.subplots(2, 2, figsize=(11, 9))
    ax[0, 0].imshow(proj[0], cmap="gray"); ax[0, 0].set_title("Projektion 0 [v,u]")
    ax[0, 1].imshow(proj.mean(0), cmap="gray"); ax[0, 1].set_title("Mittel über Winkel")
    ax[1, 0].hist(proj[:, ::4, ::4].ravel(), bins=200, log=True); ax[1, 0].set_title("Histogramm (log)")
    ax[1, 1].plot(proj[0, proj.shape[1] // 2]); ax[1, 1].set_title("Mittelzeile, Projektion 0")
    out = Path(a.png)
    fig.tight_layout(); fig.savefig(out, dpi=110)
    print(f"\nPlot gespeichert: {out}")


def cmd_fdk(a):
    case = CobraCase(a.case)
    cfg = _cfg(a)
    mu, size, spacing, origin = reconstruct_fdk(case, cfg)
    hu = _to_hu(mu, a)
    hu = np.clip(hu, -1024.0, 3071.0)
    ref, mask = _load_ref(case, cfg.vox_factor, a.ref, a.ref_valid_above)

    ref_img = None
    if cfg.vox_factor == 1 and case.has(a.ref):
        _, ref_img = read_mha(case.root / a.ref)

    if a.orient == "none":
        t = IDENTITY
    elif a.orient == "auto":
        if ref is None:
            print("[warn] keine Referenz für auto-Orientierung -> keine Transformation")
            t = IDENTITY
        else:
            t, score, table = find_best_orientation(hu, ref, mask)
            print(f"Beste Orientierung (transpose,flip_z,flip_y,flip_x) = {tuple(int(x) for x in t)}, NCC={score:.4f}")
            for tt, s in table[:4]:
                print("   ", tuple(int(x) for x in tt), f"{s:.4f}")
    else:
        t = parse_orientation(a.orient)
    hu = np.ascontiguousarray(apply_orientation(hu, t))

    if ref is not None and hu.shape == ref.shape:
        print(f"Vergleich mit {a.ref}:")
        for k, v in report(hu, ref, mask).items():
            print(f"  {k}: {v:.4f}")

    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    write_volume(
                    hu,
                    out,
                    spacing,
                    origin,
                    reference_img=ref_img,
                )
    print(f"gespeichert: {out}")


def cmd_scan(a):
    """Testet Vorzeichen-Konventionen auf grobem Gitter und vergleicht mit cbct_rtk.mha."""
    case = CobraCase(a.case)
    ref, mask = _load_ref(case, a.vox_factor)
    if ref is None:
        raise SystemExit("scan braucht cbct_rtk.mha als Referenz")
    raw = case.projections(a.simulated)
    results = []
    for osign in (1.0, -1.0):
        for asign in (1.0, -1.0):
            a.offset_sign, a.angle_sign = osign, asign
            cfg = _cfg(a)
            mu, *_ = reconstruct_fdk(case, cfg, raw=raw)
            t, score, _ = find_best_orientation(mu_to_hu(mu, cfg.mu_water), ref, mask)
            results.append((score, osign, asign, t))
            print(f"offset_sign={osign:+.0f} angle_sign={asign:+.0f} -> NCC={score:.4f} orient={tuple(int(x) for x in t)}")
    best = max(results, key=lambda r: r[0])
    print(f"\nBeste Kombination: offset_sign={best[1]:+.0f}, angle_sign={best[2]:+.0f}, "
          f"orient={','.join(str(int(x)) for x in best[3])} (NCC={best[0]:.4f})")
    print("Dann: fdk mit --offset-sign/--angle-sign/--orient wie oben (ohne --proj-bin/--vox-factor).")


def cmd_sweep(a):
    """Parameter-Sweep auf grobem Gitter: Metriken gegen Referenz je Wert."""
    case = CobraCase(a.case)
    ref, mask = _load_ref(case, a.vox_factor, a.ref, a.ref_valid_above)
    if ref is None:
        raise SystemExit(f"Referenz {a.ref} nicht gefunden")
    raw = case.projections(a.simulated)
    values = [float(v) for v in a.values.split(",")]
    print(f"Sweep {a.param} (Referenz {a.ref}, Gitter Faktor {a.vox_factor}, Binning {a.proj_bin})")
    print(f"{a.param:>12} {'NCC':>7} {'MAE_kal':>8} {'slope':>6} {'icpt':>7} {'Δ_Zentrum':>10} {'Δ_Rand':>8}")
    for v in values:
        setattr(a, a.param, v)
        cfg = _cfg(a)
        mu, size, spacing, _ = reconstruct_fdk(case, cfg, raw=raw)
        hu = _to_hu(mu, a)
        t = find_best_orientation(hu, ref, mask)[0] if a.orient == "auto" else parse_orientation(a.orient)
        hu = np.ascontiguousarray(apply_orientation(hu, t))
        r = report(hu, ref, mask)
        cal = r["fit_slope"] * hu + r["fit_intercept"]
        dc, dr = center_rim_bias(cal, ref, mask, spacing[:2])
        print(f"{v:12g} {r['NCC']:7.4f} {r['MAE_HU_nach_Kalibrierung']:8.1f} "
              f"{r['fit_slope']:6.3f} {r['fit_intercept']:7.1f} {dc:10.1f} {dr:8.1f}", flush=True)
    print("Gut = hohe NCC, niedriger MAE_kal, Δ_Zentrum und Δ_Rand beide nahe 0 "
          "(Δ = mittlere Abweichung in Gewebe nach linearer Kalibrierung).")


def cmd_compare(a):
    x = read_mha(a.a)[0].astype(np.float32)
    y = read_mha(a.b)[0].astype(np.float32)
    mask = (read_mha(a.mask)[0] > 0) if a.mask else None
    for k, v in report(x, y, mask).items():
        print(f"{k}: {v:.4f}")


def cmd_slices(a):
    """Schicht-Vergleich A vs. B (Referenz): Bilder, Differenz, Profile, radiales Cupping-Profil."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from .metrics import linear_calibration

    x, ximg = read_mha(a.a)
    y, _ = read_mha(a.b)
    x, y = x.astype(np.float32), y.astype(np.float32)
    mask = (read_mha(a.mask)[0] > 0) if a.mask else None
    if a.valid_above is not None:
        valid = y > a.valid_above  # B ungültig <= Wert (CT: -1023)
        mask = valid if mask is None else (mask & valid)
    if x.shape != y.shape:
        raise SystemExit(f"Formen verschieden: {x.shape} vs {y.shape}")
    if not a.no_cal:
        slope, icpt = linear_calibration(x, y, mask)
        x = slope * x + icpt
        print(f"A wurde linear kalibriert: A' = {slope:.4f} * A + {icpt:.1f}")
    diff = x - y
    sx = ximg.GetSpacing()
    nz, ny, nx = x.shape
    iz, iy, ix = (nz // 2 if a.z is None else a.z), ny // 2, nx // 2

    lo, hi = a.level - a.width / 2, a.level + a.width / 2
    views = [
        ("axial", lambda v: v[iz], 1.0),
        ("koronal", lambda v: v[:, iy, :], sx[2] / sx[0]),
        ("sagittal", lambda v: v[:, :, ix], sx[2] / sx[1]),
    ]
    fig = plt.figure(figsize=(15, 14))
    gs = fig.add_gridspec(4, 3, height_ratios=[1, 1, 1, 0.9])
    for r, (name, sl, asp) in enumerate(views):
        for c, (title, vol, kw) in enumerate([
            ("A", x, dict(vmin=lo, vmax=hi, cmap="gray")),
            ("B (Referenz)", y, dict(vmin=lo, vmax=hi, cmap="gray")),
            ("A - B", diff, dict(vmin=-a.diff_range, vmax=a.diff_range, cmap="seismic")),
        ]):
            ax = fig.add_subplot(gs[r, c])
            im = ax.imshow(sl(vol), aspect=asp, origin="upper" if name == "axial" else "lower", **kw)
            ax.set_title(f"{title} - {name}")
            ax.axis("off")
            if c == 2:
                fig.colorbar(im, ax=ax, fraction=0.046)

    # Profil durch die Bildmitte (axial, horizontal)
    ax = fig.add_subplot(gs[3, 0])
    ax.plot(x[iz, iy, :], label="A"); ax.plot(y[iz, iy, :], label="B", alpha=0.8)
    ax.set_title("Profil durch die Mitte (axial, x-Richtung)"); ax.set_xlabel("x [Voxel]"); ax.set_ylabel("HU"); ax.legend()

    # Radiales Profil: mittlere Differenz vs. Abstand zur Bildmitte (Cupping-Indikator)
    yy, xx = np.mgrid[0:ny, 0:nx]
    rr = np.hypot((yy - (ny - 1) / 2) * sx[1], (xx - (nx - 1) / 2) * sx[0])
    r_bins = np.arange(0, rr.max() + a.r_step, a.r_step)
    mean_d, mean_a, mean_b, rc = [], [], [], []
    inside = np.ones(x.shape, bool) if mask is None else mask
    for r0, r1 in zip(r_bins[:-1], r_bins[1:]):
        ring = ((rr >= r0) & (rr < r1))[None] & inside
        if ring.sum() > 500:
            mean_d.append(diff[ring].mean()); mean_a.append(x[ring].mean()); mean_b.append(y[ring].mean())
            rc.append(0.5 * (r0 + r1))
    ax = fig.add_subplot(gs[3, 1])
    ax.plot(rc, mean_d, "o-"); ax.axhline(0, color="k", lw=0.5)
    ax.set_title("Mittlere Differenz A-B vs. Radius (Cupping/Shading)")
    ax.set_xlabel("Radius [mm]"); ax.set_ylabel("HU")
    ax = fig.add_subplot(gs[3, 2])
    ax.hist(diff[inside].ravel()[::7], bins=200, range=(-400, 400), log=True)
    ax.set_title("Histogramm A-B (log)"); ax.set_xlabel("HU")

    out = Path(a.out); out.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout(); fig.savefig(out, dpi=100)
    d = diff[inside]
    print(f"Differenz A-B im Masken-Bereich: Mittel {d.mean():.1f} HU, Std {d.std():.1f} HU, "
          f"|Diff| 95%-Perzentil {np.percentile(np.abs(d), 95):.1f} HU")
    if len(mean_d) > 3:
        print(f"Radial: Mitte {np.mean(mean_d[:2]):.1f} HU, Rand {np.mean(mean_d[-2:]):.1f} HU "
              "(Mitte < Rand = Cupping)")
    print(f"Plot gespeichert: {out}")


def cmd_volume(args):
    from .volume_viewer import inspect_volume

    slices = None
    if args.z is not None or args.y is not None or args.x is not None:
        slices = (args.z, args.y, args.x)

    inspect_volume(
        args.volume,
        output=args.out,
        slices=slices,
    )


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("inspect-proj", help="Projektionen und Geometrie prüfen")
    p.add_argument("--case", required=True)
    p.add_argument("--simulated", action="store_true")
    p.add_argument("--png", default="inspect_projections.png")
    p.set_defaults(fn=cmd_inspect_proj)

    p = sub.add_parser("fdk", help="FDK-Rekonstruktion")
    _add_cfg_args(p)
    p.add_argument("--ref", default="cbct_rtk.mha", help="Referenz im Fall-Ordner (z. B. ct_def_masked.mha)")
    p.add_argument("--ref-valid-above", type=float, default=None, help="Voxel der Referenz <= Wert sind ungültig (CT: -1023)")
    p.add_argument("--orient", default="auto", help="auto | none | 'transpose,flip_z,flip_y,flip_x' z.B. 0,1,0,0")
    p.add_argument("--out", default="out/fdk.mha")
    p.set_defaults(fn=cmd_fdk)

    p = sub.add_parser("scan", help="Konventionen (Vorzeichen) gegen cbct_rtk.mha testen")
    _add_cfg_args(p)
    p.set_defaults(fn=cmd_scan, proj_bin=4, vox_factor=2)

    p = sub.add_parser("sweep", help="Parameter-Sweep (z. B. Dunkelwert) auf grobem Gitter")
    _add_cfg_args(p)
    p.add_argument("--param", choices=["dark", "i0_percentile", "scatter_frac", "i0"], default="dark")
    p.add_argument("--values", required=True, help="kommagetrennt, z. B. 0,600,1000,1300")
    p.add_argument("--ref", default="cbct_rtk.mha", help="Referenz im Fall-Ordner (z. B. ct_def_masked.mha)")
    p.add_argument("--ref-valid-above", type=float, default=None, help="Voxel der Referenz <= Wert sind ungültig (CT: -1023)")
    p.add_argument("--orient", default="auto")
    p.set_defaults(fn=cmd_sweep, proj_bin=4, vox_factor=2)

    p = sub.add_parser("compare", help="Zwei Volumen vergleichen")
    p.add_argument("a"); p.add_argument("b"); p.add_argument("--mask")
    p.set_defaults(fn=cmd_compare)

    p = sub.add_parser("slices", help="Schicht-Vergleich A vs. B als PNG")
    p.add_argument("a"); p.add_argument("b"); p.add_argument("--mask")
    p.add_argument("--out", default="out/compare.png")
    p.add_argument("--z", type=int, default=None, help="axiale Schicht (Standard: Mitte)")
    p.add_argument("--level", type=float, default=0.0)
    p.add_argument("--width", type=float, default=1000.0)
    p.add_argument("--diff-range", type=float, default=200.0)
    p.add_argument("--r-step", type=float, default=10.0, help="Ringbreite in mm für das radiale Profil")
    p.add_argument("--no-cal", action="store_true", help="A nicht linear auf B kalibrieren")
    p.add_argument("--valid-above", type=float, default=None, help="B-Voxel <= Wert ungültig (CT: -1023)")
    p.set_defaults(fn=cmd_slices)
#volume parser
    p = sub.add_parser(
        "volume",
        help="Inspect and visualize a MetaImage volume"
    )
    p.add_argument("volume", help="Path to .mha or .mhd file")
    p.add_argument("--out", default=None, help="Optional PNG output")
    p.add_argument("--z", type=int, default=None)
    p.add_argument("--y", type=int, default=None)
    p.add_argument("--x", type=int, default=None)
    p.set_defaults(fn=cmd_volume)
    args = ap.parse_args()
    args.fn(args)


if __name__ == "__main__":
    main()
