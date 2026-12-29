<p align="center">
  <img src="pysphero/assets/pysphero_logo.png" alt="PySphero Logo" width="128" />
</p>

<h1 align="center">PySphero</h1>

<p align="center">
  <a href="CHANGELOG.md"><img src="https://img.shields.io/badge/version-0.6.0-blue.svg" alt="Version" /></a>
  <a href="pyproject.toml"><img src="https://img.shields.io/badge/python-3.10%2B-3776ab.svg" alt="Python" /></a>
  <a href="requirements.txt"><img src="https://img.shields.io/badge/GUI-PySide6%20(Qt6)-41cd52.svg" alt="GUI" /></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-MIT-green.svg" alt="License: MIT" /></a>
</p>

**PySphero** is a fast, open-source desktop application for **automated size distribution analysis of spherical particles** across **optical microscopy (OM)**, **electron microscopy (SEM / TEM)**, and calibrated macroscopy images.

Built with Python, OpenCV, scikit-image, Astropy, KDEpy, and PySide6, PySphero combines sub-pixel sphere detection, rigorous number- and volume-weighted metrology, interactive visual QA, and multi-image batch processing in a lightweight native desktop interface.

<p align="center">
  <img src="docs/images/pysphero_screenshot.png" alt="PySphero Visual Analysis Screenshot" width="100%" />
</p>
<p align="center">
  <em>Automated detection of 2,467 emulsion droplets in optical microscopy (A = 0.930, C = 0.958, Q = 1812.8) with border exclusion, live quality control, and positive-support KDE.</em>
</p>

---

## Documentation

| Document | Contents |
| --- | --- |
| **[Tutorial & Parameter Reference](docs/TUTORIAL.md)** | Step-by-step workflow, detailed reference for **every editable parameter**, interactive tools, batch mode, and practical tuning recipes (OM, SEM, TEM). |
| **[Metrology & Statistical Reference](docs/METROLOGY.md)** | Exact mathematical definitions of $D_n$, $D_v$, $D[3,2]$, $D[4,3]$, Span, border-effect filtering, Bayesian Blocks, and positive-support KDE ($d > 0$). |
| **[Export File Formats](docs/EXPORT_FORMAT.md)** | Schema of exported CSVs, reproducible JSON reports, 600 dpi PNG figures, and Python/`pandas` loading examples. |
| **[Changelog](CHANGELOG.md)** | Release history and version notes. |
| **[Contributing](CONTRIBUTING.md)** | Development setup, testing, and pull request guidelines. |

---

## Use Cases

- **Materials Science & Metallurgy**: additive manufacturing metal powders (SEM), glass/ceramic/polymer microspheres, spherical gas pores in welds/castings/CT slices, ductile iron graphite nodules.
- **Nanomaterials & Catalysis**: metallic/oxide nanoparticles (TEM/STEM) and specific surface area estimation via Sauter mean diameter $D[3,2]$.
- **Chemistry, Formulation & Microfluidics**: emulsion droplets, foams, monodispersity control (CV %, Span), coalescence studies, microcapsules.
- **Process Engineering & Fluids**: spray/aerosol shadowgraphy ($D[3,2]$), bubbly flows, cavitation.
- **Life & Environmental Sciences**: cellular spheroids, pollen, spores, microalgae, yeast, Petri dish colonies, microplastics.
- **Industrial QA**: calibrated macro photography (solder balls, beads, granules, seeds).

---

## Key Features

- **Three Complementary Detection Engines + Unified Physics-Guided Auto-Tune**:
  - **Circular Hough ALT (`cv.HOUGH_GRADIENT_ALT`)**: sub-pixel floating-point circle detection, ideal for brightfield optical droplets and well-defined circular outlines.
  - **EDCircles (`cv.ximgproc` EdgeDrawing + Helmholtz NFA)**: ultra-fast, parameter-light *a-contrario* arc-based detector that excels on textured **SEM** capsules/powders and overlapping spheres.
  - **Watershed v2 (`scikit-image`)**: Otsu / **Sauvola** local / Adaptive / Manual thresholding, **H-maxima** prominence seed markers, internal reflection hole-filling, **Taubin algebraic circle fitting** on un-occluded outer arcs with RMS circularity rejection (eliminates diameter underestimation on touching spheres and rejects unsplit aggregates), and circularity/eccentricity filtering.
  - **Unified Physics-Guided Auto-Tune**: strictly stateless 3-stage optimizer (**Stratified Sobol Global Exploration** across coupled preprocessing & engine parameters $\rightarrow$ **Full-Resolution Coupled Refinement** with 2D grids & bidirectional radius bounds $\rightarrow$ **Continuous Local Polish**), maximizing the exact same unified `A`/`C`/`Q` quality score displayed in Tab 1, with a non-modal clickable Engine Podium and 1-click undo.
- **Universal Sub-Pixel Radial Edge Refinement**: snaps detected radii to the true interior sub-pixel outer-boundary radial gradient peak across 36 angles, with automatic outer-boundary polarity disambiguation (prevents inner Becke-ring snapping on defocused brightfield droplets and avoids boundary-wall pileups).
- **Rich Preprocessing & Artifact Rejection**: color channel selection (`Gray`/`R`/`G`/`B`/`HSV`), grayscale inversion, background correction (Gaussian flat-field, ImageJ-style Rolling Ball bright/dark, top-hat/black-hat), percentile contrast stretching & Gamma, CLAHE, denoising (Median, Gaussian, edge-preserving Bilateral), Unsharp Mask sharpening, border-effect exclusion, unified vectorized local contrast filtering, and `cKDTree`-accelerated geometric overlap NMS.
- **Complete Granulometry Metrology**:
  - **Number-weighted**: $N$, $d_{\text{mean}}$, $\sigma$ (`ddof=1`), CV %, $D_{n10}$, $D_{n50}$, $D_{n90}$, $\text{Span}_n$.
  - **Volume-weighted ($d^3$)**: $D_{v10}$, $D_{v50}$, $D_{v90}$, $\text{Span}_v$, Sauter $D[3,2]$, De Brouckere $D[4,3]$.
  - **ISO 13322-1 Miles-Lantuéjoul Border Correction**: optional inverse-probability weighting $w_i = W H / ((W - d_i)(H - d_i))$ eliminating frame-edge sampling bias against large spheres across both Number and Volume metrics, histograms, and KDEs.
  - **Adaptive Histograms & Positive-Support KDE ($d > 0$)**: Bayesian Blocks / Freedman-Diaconis / Scott + log-space or zero-reflected KDE (Silverman / ISJ) + sample-size warning ($N < 200$).
- **Modern Light & Dark Desktop UI & Interactive Visual QA**: cohesive Light/Dark theme switcher with inline vector SVG icons, welcome dropzone screen with 1-click example launchers, drag-and-drop for micrographs & JSON profiles, keyboard shortcuts (`Ctrl+O`, `Ctrl+S`, `Ctrl+T`, `Ctrl+E`, `Space`, `←`/`→`), background `QThread` detection, vectorized `PatchCollection` overlays with circular color swatches, live unsupervised detection quality table (**`A`**, **`C`**, **`Q`**) centered directly beneath the micrograph, 2-click scale bar calibration, **interactive 4-edge draggable ROI crop bars**, click-to-delete false positives, and click-and-drag manual sphere addition.
- **Batch Mode & Reproducible Exports**: aggregate statistics across folders of micrographs and export raw CSVs, per-image summaries, full JSON reports (including all exact parameters), and 600 dpi PNG figures.

---

## Quick Start

### Option A — One-Click Smart Launcher (Recommended)

Download the latest release (or clone the repository) and run the smart launcher:
- **Windows**: double-click **`launch.bat`**
- **macOS / Linux**: run **`./launch.sh`** (or `bash launch.sh`)

The launcher automatically:
1. Uses a local `.venv` if one already exists;
2. Otherwise checks your active/system Python — if all dependencies are already installed, **PySphero launches immediately without duplicating packages**;
3. If packages are missing, prompts you to either create an isolated `.venv` *(recommended)* or install into your current Python environment.

> **Lightweight footprint:** PySphero depends on `PySide6-Essentials` (no bundled Chromium `WebEngine`), keeping disk usage lean.

### Option B — Manual Installation

```bash
git clone https://github.com/remi-duclos/PySphero.git
cd PySphero

python -m venv .venv
# Windows (PowerShell):
.\.venv\Scripts\Activate.ps1
# macOS / Linux:
# source .venv/bin/activate

pip install -r requirements.txt
python run.py
```

### Try the included real microscopy examples

Two anonymized real micrographs are included in `examples/` so you can test PySphero immediately:
- `examples/OM_emulsion_droplets.bmp` — Optical microscopy of emulsion droplets
- `examples/SEM_capsules.png` — Scanning electron microscopy (SEM) of spherical capsules

Open either image (or run **3. Batch Processing** on the `examples/` folder) — see [docs/TUTORIAL.md](docs/TUTORIAL.md) for a 5-minute walkthrough.

---

## Project Structure

```text
PySphero/
├── run.py                          # Desktop application entry point
├── launch.bat                      # Smart double-click launcher for Windows
├── launch.sh                       # Smart launcher for macOS / Linux
├── requirements.txt                # Python dependencies
├── pyproject.toml                  # Project metadata & pytest configuration
├── LICENSE                         # MIT License
├── CITATION.cff                    # GitHub citation metadata
├── CHANGELOG.md                    # Release notes
├── CONTRIBUTING.md                 # Contribution guidelines
├── docs/
│   ├── images/                     # README screenshots
│   ├── TUTORIAL.md                 # Full workflow guide & parameter reference
│   ├── METROLOGY.md                # Mathematical definitions & KDE reference
│   └── EXPORT_FORMAT.md            # Export file schemas & pandas examples
├── pysphero/
│   ├── assets/                     # Application logo PNG, multi-size Windows ICO & crisp chevron SVGs
│   ├── models.py                   # JSON-serializable dataclasses
│   ├── image_io.py                 # RGB loading (Unicode-safe), TIFF/EXIF scale, ROI crop
│   ├── detection.py                # Preprocessing, Hough ALT, EDCircles NFA, Watershed v2, radial refine, cKDTree NMS
│   ├── quality.py                  # Unified bilinear physics-based quality scoring (A, C, U, Q) & batch contrast
│   ├── autotune_spaces.py          # Stateless diagnostics, Sobol sampling, full-kernel scaling & search spaces
│   ├── autotune.py                 # Unified 3-stage parallel Auto-Tune optimizer (Sobol -> Refine -> Polish)
│   ├── metrology.py                # Number/Volume metrics, ISO Miles-Lantuéjoul, Bayesian Blocks, KDE
│   ├── plotting.py                 # Vectorized Matplotlib overlays & distribution plots
│   ├── export.py                   # CSV, JSON reports, and 600 dpi PNG export
│   ├── presets.py                  # Persistent calibration presets (OM/SEM/TEM)
│   └── gui/
│       ├── main_window.py          # Main PySide6 desktop window
│       ├── theme.py                # Light & Dark QSS design system + inline SVG icon library
│       ├── autotune_dialog.py      # Auto-Tune configuration & live engine podium dialogs
│       ├── batch_export_dialog.py  # Selectable aggregated & per-image batch export dialog
│       ├── canvas.py               # Interactive Matplotlib canvases (4-bar crop, calib, add/delete)
│       └── batch_worker.py         # Background QThread workers
├── examples/
│   ├── OM_emulsion_droplets.bmp    # Sample optical micrograph (emulsion droplets)
│   └── SEM_capsules.png            # Sample SEM micrograph (spherical capsules)
└── parameters/                     # Default folder for saved JSON parameter profiles
```

---

## Citation & License

- **License**: Released under the [MIT License](LICENSE).
- **Citation**: If you use PySphero in academic work, please use GitHub's **"Cite this repository"** button (powered by [CITATION.cff](CITATION.cff)).
