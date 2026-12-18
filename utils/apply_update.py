"""Spielt die Scatter-/HU-/--ref-Erweiterungen in dein bestehendes cobra-Projekt ein,
ohne deine eigenen Änderungen (z. B. den `volume`-Befehl) zu überschreiben.

Aufruf (im Repo-Hauptordner):   python apply_update.py
Legt von jeder geänderten Datei eine .bak-Kopie an. Idempotent: ein zweiter Lauf ändert nichts.
"""
import sys
from pathlib import Path
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))
ROOT = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(".")

R = []  # (Datei, alt, neu)

# ---------------- preprocess.py ----------------
R.append(("cobra/preprocess.py",
"    dark: float = 0.0,\n) -> np.ndarray:",
"    dark: float = 0.0,\n    scatter_frac: float = 0.0,\n) -> np.ndarray:"))
R.append(("cobra/preprocess.py",
"    dark: konstanter Offset, der vor dem Logarithmus von I (und I0) abgezogen wird.\n",
"""    dark: konstanter Offset, der vor dem Logarithmus von I (und I0) abgezogen wird.
    scatter_frac: einfaches Streustrahlungsmodell: pro Projektion k wird S_k = scatter_frac * mean(I_k)
        gleichmäßig über den Detektor von I UND I0 abgezogen (Streuung addiert sich auch in Luft).
        Hebt vor allem stark geschwächte Strahlen an -> weniger Cupping, größere HU-Spreizung.
"""))
R.append(("cobra/preprocess.py",
"    out = -np.log(np.maximum(p, eps) / np.maximum(i0, eps))",
"""    if scatter_frac:
        sk = np.float32(scatter_frac) * p.mean(axis=(1, 2), keepdims=True)
        i0 = np.asarray(i0, dtype=np.float32) - sk
        p = p - sk
    out = -np.log(np.maximum(p, eps) / np.maximum(i0, eps))"""))

# ---------------- pipeline.py ----------------
R.append(("cobra/pipeline.py",
"    dark: float = 0.0                # Dunkelwert-Offset der Intensitäten\n",
"    dark: float = 0.0                # Dunkelwert-Offset der Intensitäten\n    scatter_frac: float = 0.0        # uniformes Streustrahlungs-Modell (siehe preprocess)\n"))
R.append(("cobra/pipeline.py",
"scale=cfg.line_integral_scale, dark=cfg.dark,",
"scale=cfg.line_integral_scale, dark=cfg.dark,\n        scatter_frac=cfg.scatter_frac,"))

# ---------------- cli.py ----------------
R.append(("cobra/cli.py",
'    p.add_argument("--li-scale"',
'''    p.add_argument("--scatter-frac", type=float, default=0.0, help="uniformes Scatter-Modell: S_k = frac * mean(I_k) (z. B. 0.05)")
    p.add_argument("--hu-a", type=float, default=None, help="HU = a*mu + b (statt mu_water-Formel)")
    p.add_argument("--hu-b", type=float, default=None)
    p.add_argument("--li-scale"'''))
R.append(("cobra/cli.py",
"i0_percentile=a.i0_percentile, dark=a.dark,",
"i0_percentile=a.i0_percentile, dark=a.dark, scatter_frac=a.scatter_frac,"))
R.append(("cobra/cli.py",
"def _cfg(a) -> FDKConfig:",
'''def _to_hu(mu, a):
    if a.hu_a is not None:
        return a.hu_a * mu + (a.hu_b or 0.0)
    return mu_to_hu(mu, a.mu_water)


def _cfg(a) -> FDKConfig:'''))
R.append(("cobra/cli.py",
"    hu = mu_to_hu(mu, cfg.mu_water)\n    ref, mask = _load_ref(case, cfg.vox_factor)",
"    hu = _to_hu(mu, a)\n    ref, mask = _load_ref(case, cfg.vox_factor, a.ref, a.ref_valid_above)"))
R.append(("cobra/cli.py",
'    p.add_argument("--orient", default="auto", help="auto | none',
'    p.add_argument("--ref", default="cbct_rtk.mha", help="Referenz im Fall-Ordner (z. B. ct_def_masked.mha)")\n    p.add_argument("--ref-valid-above", type=float, default=None, help="Voxel der Referenz <= Wert sind ungültig (CT: -1023)")\n    p.add_argument("--orient", default="auto", help="auto | none'))
R.append(("cobra/cli.py",
"        hu = mu_to_hu(mu, cfg.mu_water)\n        t = find_best_orientation(hu, ref, mask)[0] if a.orient",
"        hu = _to_hu(mu, a)\n        t = find_best_orientation(hu, ref, mask)[0] if a.orient"))
R.append(("cobra/cli.py",
('choices=["dark", "i0_percentile"]', 'choices=["dark", "i0_percentile", "scatter_frac"]'),
'choices=["dark", "i0_percentile", "scatter_frac", "i0"]'))
R.append(("cobra/cli.py",
'print(f"{v:12.1f} {r[',
'print(f"{v:12g} {r['))
R.append(("cobra/cli.py",
'print("Vergleich mit cbct_rtk.mha:")',
'print(f"Vergleich mit {a.ref}:")'))

# ---- Gültigkeitsmaske der Referenz (z. B. ct_def_masked: -1024 = ungültig) ----
R.append(("cobra/cli.py",
'def _load_ref(case: CobraCase, f: int, ref_name: str = "cbct_rtk.mha"):',
'def _load_ref(case: CobraCase, f: int, ref_name: str = "cbct_rtk.mha", valid_above=None):'))
R.append(("cobra/cli.py",
"        mask = m > 0.5\n    return ref, mask",
"""        mask = m > 0.5
    if ref is not None and valid_above is not None:
        valid = ref > valid_above  # z. B. ct_def_masked: -1024 = außerhalb des CT-Bereichs
        mask = valid if mask is None else (mask & valid)
    return ref, mask"""))
R.append(("cobra/cli.py",
"    ref, mask = _load_ref(case, a.vox_factor, a.ref)\n    if ref is None:\n        raise SystemExit(f\"Referenz {a.ref} nicht gefunden\")",
"    ref, mask = _load_ref(case, a.vox_factor, a.ref, a.ref_valid_above)\n    if ref is None:\n        raise SystemExit(f\"Referenz {a.ref} nicht gefunden\")"))
R.append(("cobra/cli.py",
'    p.add_argument("--orient", default="auto")\n',
'    p.add_argument("--ref-valid-above", type=float, default=None, help="Voxel der Referenz <= Wert sind ungültig (CT: -1023)")\n    p.add_argument("--orient", default="auto")\n'))
R.append(("cobra/cli.py",
"    mask = (read_mha(a.mask)[0] > 0) if a.mask else None\n    if x.shape != y.shape:",
"""    mask = (read_mha(a.mask)[0] > 0) if a.mask else None
    if a.valid_above is not None:
        valid = y > a.valid_above  # B ungültig <= Wert (CT: -1023)
        mask = valid if mask is None else (mask & valid)
    if x.shape != y.shape:"""))
R.append(("cobra/cli.py",
'    p.add_argument("--no-cal", action="store_true", help="A nicht linear auf B kalibrieren")',
'    p.add_argument("--no-cal", action="store_true", help="A nicht linear auf B kalibrieren")\n    p.add_argument("--valid-above", type=float, default=None, help="B-Voxel <= Wert ungültig (CT: -1023)")'))

# ---- Runde 2: expliziter I0-Wert + Sättigungsbehandlung (uint16-Maximum = Luft, p = 0) ----
R.append(("cobra/preprocess.py",
"    if dark:\n        # konstanter Dunkelwert (Detektor-Offset), der in den Rohdaten noch enthalten sein könnte\n",
"""    # Sättigung: uint16-Pixel am Maximum sind abgeschnitten (Luft); sie bekommen unten p = 0,
    # auch wenn ein größerer i0 vorgegeben wird (sonst fälschlich p = ln(i0/65535) > 0).
    pa = np.asarray(proj)
    sat_mask = (pa >= np.iinfo(pa.dtype).max) if pa.dtype.kind in "ui" else None

    if dark:
        # konstanter Dunkelwert (Detektor-Offset), der in den Rohdaten noch enthalten sein könnte
"""))
R.append(("cobra/preprocess.py",
"    return np.maximum(out, 0.0).astype(np.float32)  # I > I0 (Rauschen) -> 0",
"""    out = np.maximum(out, 0.0).astype(np.float32)  # I > I0 (Rauschen) -> 0
    if sat_mask is not None:
        out[sat_mask] = 0.0
    return out"""))
R.append(("cobra/pipeline.py",
"    scatter_frac: float = 0.0        # uniformes Streustrahlungs-Modell (siehe preprocess)\n",
"    scatter_frac: float = 0.0        # uniformes Streustrahlungs-Modell (siehe preprocess)\n    i0: float | None = None          # expliziter Luftwert I0 (None = Perzentil der Daten)\n"))
R.append(("cobra/pipeline.py",
"        scatter_frac=cfg.scatter_frac,",
"        scatter_frac=cfg.scatter_frac, i0=cfg.i0,"))
R.append(("cobra/cli.py",
'    p.add_argument("--scatter-frac"',
'    p.add_argument("--i0", type=float, default=None, help="expliziter Luftwert I0 (z. B. 80000; Standard: aus den Daten)")\n    p.add_argument("--scatter-frac"'))
R.append(("cobra/cli.py",
"scatter_frac=a.scatter_frac,",
"scatter_frac=a.scatter_frac, i0=a.i0,"))


# ---- Runde 3: Korrekturkurve (--curve); neue Dateien: cobra/forward.py, cobra/curve.py, cobra/cli_calib.py ----
R.append(("cobra/pipeline.py",
"    i0: float | None = None          # expliziter Luftwert I0 (None = Perzentil der Daten)\n",
"    i0: float | None = None          # expliziter Luftwert I0 (None = Perzentil der Daten)\n    curve: dict | None = None        # Korrekturkurve p -> mu_w*q (siehe curve.py)\n"))
R.append(("cobra/pipeline.py",
"    p = bin_projections(p, cfg.proj_bin)\n",
"    if cfg.curve is not None:\n        from .curve import apply_curve\n\n        p = apply_curve(p, cfg.curve)\n    p = bin_projections(p, cfg.proj_bin)\n"))
R.append(("cobra/cli.py",
'    p.add_argument("--i0", type=float',
'    p.add_argument("--curve", default=None, help="Korrekturkurve (JSON aus cli_calib fit-curve); setzt mu_water und i0")\n    p.add_argument("--i0", type=float'))
R.append(("cobra/cli.py",
"def _cfg(a) -> FDKConfig:\n",
"def _cfg(a) -> FDKConfig:\n    from .curve import curve_from_args\n\n    curve = curve_from_args(a)\n"))
R.append(("cobra/cli.py",
"scatter_frac=a.scatter_frac, i0=a.i0,",
"scatter_frac=a.scatter_frac, i0=a.i0, curve=curve,"))

def main():
    by_file = {}
    for f, old, new in R:
        by_file.setdefault(f, []).append((old, new))
    problems = []
    for f, items in by_file.items():
        path = ROOT / f
        if not path.exists():
            print(f"[FEHLT]   {f}"); problems.append((f, "Datei nicht gefunden")); continue
        text = path.read_text(encoding="utf-8")
        orig, changed = text, 0
        for old, new in items:
            olds = old if isinstance(old, tuple) else (old,)
            label = olds[0].strip().splitlines()[0][:60]
            if new in text and all(o not in text.replace(new, "") for o in olds):
                print(f"[schon da] {f}: {label}")
                continue
            hits = [o for o in olds if text.count(o) == 1]
            if not hits:
                multi = any(text.count(o) > 1 for o in olds)
                print(f"[ANKER {'MEHRFACH' if multi else 'FEHLT'}] {f}: {label}")
                problems.append((f, label))
                continue
            text = text.replace(hits[0], new)
            changed += 1
            print(f"[ok]      {f}: {label}")
        if text != orig:
            path.with_suffix(path.suffix + ".bak").write_text(orig, encoding="utf-8")
            path.write_text(text, encoding="utf-8")
    print()
    if problems:
        print(f"{len(problems)} Stelle(n) konnten nicht automatisch angepasst werden (deine Datei weicht ab).")
        print("Schick mir die Ausgabe hier, dann gebe ich dir die genaue manuelle Änderung.")
    else:
        print("Fertig, alles angewendet.")

if __name__ == "__main__":
    main()
