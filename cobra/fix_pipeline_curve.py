"""Fügt --curve-Unterstützung in cobra/pipeline.py ein, ohne feste Zeilen vorauszusetzen.

Aufruf (im Repo-Hauptordner):   python fix_pipeline_curve.py [cobra/pipeline.py]
Macht zwei Dinge (jeweils nur, wenn noch nicht vorhanden; legt eine .bak an):
  1. Feld `curve: dict | None = None` in der Klasse FDKConfig
  2. Anwendung der Kurve direkt NACH dem Aufruf von to_line_integrals(...) und VOR allen anderen
     Änderungen an den Projektionen (Binning, Winkel-/Detektor-Gewichte). Reihenfolge ist wichtig:
     die Kurve ist nichtlinear und gehört auf die ungewichteten Linienintegrale.
"""
import re
import sys
from pathlib import Path

path = Path(sys.argv[1] if len(sys.argv) > 1 else "cobra/pipeline.py")
text = path.read_text(encoding="utf-8")
lines = text.split("\n")
changed = False

# ---- 1) Feld in FDKConfig ----
if not re.search(r"^\s+curve\s*:", text, re.M):
    ci = next((k for k, l in enumerate(lines) if re.match(r"\s*class\s+FDKConfig\b", l)), None)
    if ci is None:
        sys.exit("FEHLER: class FDKConfig nicht gefunden")
    last = None
    for k in range(ci + 1, len(lines)):
        l = lines[k]
        if l.strip() == "":
            continue
        if not l.startswith("    "):
            break  # Klassenende
        if re.match(r"^    def\s", l) or l.strip().startswith("@"):
            break  # ab hier Methoden
        if re.match(r"^    \w+\s*:\s*[^=]+=", l):
            last = k
    if last is None:
        sys.exit("FEHLER: kein Feld in FDKConfig gefunden")
    lines.insert(last + 1, "    curve: dict | None = None        # Korrekturkurve p -> mu_w*q (siehe curve.py)")
    changed = True
    print(f"[ok] Feld 'curve' in FDKConfig eingefügt (nach Zeile {last + 1})")
else:
    print("[schon da] Feld 'curve' in FDKConfig")

# ---- 2) Anwendung der Kurve nach to_line_integrals ----
text2 = "\n".join(lines)
if "apply_curve" not in text2:
    j = next((k for k, l in enumerate(lines) if re.match(r"^\s*\w+\s*=\s*to_line_integrals\(", l)), None)
    if j is None:
        sys.exit("FEHLER: Aufruf '<var> = to_line_integrals(' nicht gefunden")
    var = re.match(r"^\s*(\w+)\s*=", lines[j]).group(1)
    indent = re.match(r"^(\s*)", lines[j]).group(1)
    depth, e = 0, j
    while True:
        depth += lines[e].count("(") - lines[e].count(")")
        if depth <= 0:
            break
        e += 1
    block = [
        f"{indent}if cfg.curve is not None:",
        f"{indent}    from .curve import apply_curve",
        "",
        f"{indent}    {var} = apply_curve({var}, cfg.curve)",
    ]
    lines[e + 1:e + 1] = block
    changed = True
    print(f"[ok] Kurvenanwendung nach to_line_integrals (Variable '{var}', Zeile {e + 1}) eingefügt")
else:
    print("[schon da] Kurvenanwendung (apply_curve)")

if changed:
    path.with_suffix(path.suffix + ".bak").write_text(text, encoding="utf-8")
    path.write_text("\n".join(lines), encoding="utf-8")
    print(f"Geschrieben: {path} (Sicherung: {path.name}.bak)")
else:
    print("Nichts zu tun.")
