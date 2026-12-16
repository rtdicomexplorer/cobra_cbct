# COBRA – CBCT-Rekonstruktion (FDK-Baseline mit ASTRA)

Ziel: verstehen, wie Cone-Beam-CT-Rekonstruktion funktioniert, eine saubere Baseline bauen
und sie dann Schritt für Schritt verbessern (Scatter, Rauschen, iterative Verfahren, Deep Learning).

## Setup

```bash
pip install -r requirements.txt        # inkl. numba für das CPU-Backend (Standard)
```

**Backends:** `--backend cpu` (Standard, kein GPU nötig, Numba nutzt alle Kerne) und
`--backend astra` (GPU, später). Für ASTRA: `conda install -c astra-toolbox -c nvidia astra-toolbox`.
Beide verwenden dieselbe Geometrie. Der y-Achsen-Sinn im Volumen ist beim GPU-Backend nach
bestem Wissen identisch, aber nicht verifiziert: dort einmal `scan` bzw. `--orient auto` wiederholen.
Das CPU-FDK ist mit einem analytischen Kugel-Phantom inkl. Half-Fan-Detektor getestet (`pytest tests`).

Tipp: `scan` läuft auf grobem Gitter (Binning 4, 2-mm-Voxel). Die volle Rekonstruktion
(410x410x264 Voxel, 356 Projektionen) braucht auf der CPU je nach Kernanzahl einige Minuten.
Threads steuern: `set NUMBA_NUM_THREADS=8` (Windows) bzw. `export NUMBA_NUM_THREADS=8`.

Fall-Ordner (z. B. `DATEN/fall01/`) enthält die `.mha`-Dateien sowie die YAML- und XML-Dateien
(Geometrie = die `*.xml`, wird automatisch gefunden).

## Ablauf

```bash
# 1) Projektionen + Geometrie prüfen (Intensität oder Linienintegral? Offsets? Winkel?)
python -m cobra.cli inspect-proj --case DATEN/fall01

# 2) Konventionen (Drehsinn, Offset-Vorzeichen, Achsen) gegen cbct_rtk.mha testen (grob, schnell)
python -m cobra.cli scan --case DATEN/fall01

# 3) Volle FDK-Rekonstruktion mit den gefundenen Einstellungen
python -m cobra.cli fdk --case DATEN/fall01 --out out/fdk.mha \
    --offset-sign 1 --angle-sign 1 --orient auto

# 4) Zwei Volumen vergleichen
python -m cobra.cli compare out/fdk.mha DATEN/fall01/cbct_rtk.mha --mask DATEN/fall01/fov_cbct.mha
```

Tests (ohne GPU): `pytest tests`

## Wie FDK funktioniert (Kurzfassung)

1. **Vorverarbeitung**: Rohintensität `I` -> Linienintegral `p = -ln(I/I0)`. Das ist das Integral
   des Schwächungskoeffizienten entlang des Strahls.
2. **Gewichtung**: Cosinus-Gewichtung (Strahlen mit größerem Kegelwinkel sind länger).
   Hier zusätzlich **Half-Fan-Gewichte** (`preprocess.displaced_detector_weights`): Der Detektor
   ist bei Elekta-XVI um ca. 112 mm verschoben, nur ein schmaler Streifen um die Rotationsachse
   wird doppelt gemessen. Dort wird sin-förmig übergeblendet, sonst entstehen Streifen/Doppelkanten.
3. **Rampenfilter** entlang der Detektorzeilen (ASTRA: `FilterType`, z. B. `ram-lak`, `hann`
   für weniger Rauschen bei weniger Auflösung).
4. **Rückprojektion** mit Abstandsgewichtung 1/U² ins Volumen (`fdk_cpu.py` bzw. ASTRA `FDK_CUDA`).
5. **mu -> HU**: `HU = 1000 * (mu - mu_wasser) / mu_wasser`; `mu_wasser` ist ein Startwert,
   danach linear gegen die Referenz kalibrieren (`metrics.linear_calibration`).

Dateien: `geometry.py` (RTK-XML -> ASTRA-Vektoren), `preprocess.py`, `fdk_cpu.py`, `fdk.py` (ASTRA), `pipeline.py`,
`orient.py` (Achsen-Suche), `metrics.py`, `cli.py`.

## Offene Punkte (bewusst konfigurierbar statt geraten)

- **Projektionsformat**: Intensitäten oder skalierte Linienintegrale? -> `inspect-proj`, dann
  `--proj-mode`. Bei Intensitäten ist `I0` die große Unbekannte (global vs. `per_pixel`,
  Bowtie-Filter). Das ist bereits eine Fehlerquelle für Cupping.
- **Vorzeichen** von `ProjectionOffsetX` und Drehsinn: `scan` probiert alle Varianten und nimmt
  die mit der höchsten Korrelation zu `cbct_rtk.mha`.
- **Achsen** (Flips/Transposition zwischen ASTRA und ITK-Gitter): automatisch per `--orient auto`.
- `InPlaneAngle`/`OutOfPlaneAngle` != 0 werden noch ignoriert (Warnung).
- `FDK_CUDA` mit `cone_vec` und pro-Projektion-Offsets (Flexmap) ist nicht von mir getestet;
  falls ASTRA meckert, zuerst mit konstanten Offsets (Mittelwert) probieren.

## Roadmap (Verbesserungen)

1. FDK-Baseline validieren (NCC/MAE gegen `cbct_rtk.mha` und `cbct_clinical.mha`).
2. **Scatter-Korrektur** (größter Hebel): erst einfache Faltungs-/Kernel-Schätzung auf den
   Projektionen, dann Vergleich mit `projections_simulated.mha` (dort ist die Wahrheit bekannt).
3. Beam-Hardening-Korrektur (Polynom auf Linienintegralen), Bad-Pixel/Lag.
4. **Iterativ**: SIRT/CGLS in ASTRA, dann TV-regularisiert (Rauschen), mit Half-Fan-Daten.
5. Bewegungsrobustheit, Deep-Learning-Nachbearbeitung (z. B. Projektions- oder Bild-U-Net),
   Evaluation gegen `ct_def_masked.mha` (deformiertes Planungs-CT) im FOV.



## Run the corrected full-resolution reconstruction
- python -m cobra.cli fdk `
    --case "daten\A\A002" `
    --backend cpu `
    --proj-bin 1 `
    --vox-factor 1 `
    --filter ram-lak `
    --proj-mode intensity `
    --i0-mode global `
    --offset-sign -1 `
    --angle-sign 1 `
    --orient "1,1,0,0" `
    --out "out\fdk_corrected.mha"
### display the volume created
-  python -m cobra.cli volume "out\fdk_corrected.mha" --out "out\fdk_visualization.png"

### Compare the corrected reconstruction
- python -m cobra.cli slices `
    out\fdk_corrected.mha `
    "daten\A\A002\cbct_rtk.mha" `
    --mask "daten\A\A002\fov_cbct.mha" `
    --out "out\corrected_vs_rtk.png"
- python -m cobra.cli slices `
    out\fdk_corrected.mha `
    "daten\A\A002\ct_def_masked.mha" `
    --mask "daten\A\A002\fov_cbct.mha" `
    --out "out\corrected_vs_ct.png"