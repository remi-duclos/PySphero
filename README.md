# PySphero

[![Version](https://img.shields.io/badge/version-0.2.0-blue.svg)](CHANGELOG.md)
[![Python](https://img.shields.io/badge/python-3.10%2B-3776ab.svg)](pyproject.toml)
[![GUI](https://img.shields.io/badge/GUI-PySide6%20(Qt6)-41cd52.svg)](requirements.txt)
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)

**PySphero** is a fast, open-source desktop application for **automated size distribution analysis of spherical particles** across **optical microscopy (OM)**, **electron microscopy (SEM / TEM)**, and calibrated macroscopy images.

Built with Python, OpenCV, scikit-image, Astropy, KDEpy, and PySide6, PySphero combines sub-pixel sphere detection, rigorous number- and volume-weighted metrology, interactive visual QA, and multi-image batch processing in a lightweight native desktop interface.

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

- **Dual Detection Engines**:
  - **Circular Hough ALT (`cv.HOUGH_GRADIENT_ALT`)** with full sub-pixel floating-point radii.
  - **Distance-Transform Watershed (`scikit-image`)** with Otsu / Adaptive / Manual thresholding, internal reflection hole-filling, touching-sphere splitting, and **circularity / eccentricity** filtering.
- **Rich Preprocessing & Artifact Rejection**: color channel selection (`Gray`/`R`/`G`/`B`/`HSV`), grayscale inversion, background correction (Gaussian flat-field, ImageJ-style Rolling Ball bright/dark, top-hat/black-hat), percentile contrast stretching & Gamma, CLAHE, denoising (Median, Gaussian, edge-preserving Bilateral), Unsharp Mask sharpening, border-effect exclusion, local contrast filtering, and geometric overlap NMS.
- **Complete Granulometry Metrology**:
  - **Number-weighted**: $N$, $d_{\text{mean}}$, $\sigma$ (`ddof=1`), CV %, $D_{n10}$, $D_{n50}$, $D_{n90}$, $\text{Span}_n$.
  - **Volume-weighted ($d^3$)**: $D_{v10}$, $D_{v50}$, $D_{v90}$, $\text{Span}_v$, Sauter $D[3,2]$, De Brouckere $D[4,3]$.
  - **Adaptive Histograms & Positive-Support KDE ($d > 0$)**: Bayesian Blocks / Freedman-Diaconis + log-space or zero-reflected KDE (Silverman / ISJ) + sample-size warning ($N < 200$).
- **Fluid Interactive UI**: background `QThread` detection, vectorized `PatchCollection` overlays, live in-place circle styling (**color**, **opacity**, **linewidth**, **centers**), 2-click scale bar calibration, click-to-delete false positives, and click-and-drag manual sphere addition.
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

### Try the included synthetic demo images

```bash
python examples/generate_demo_images.py
```

Open `examples/demo_OM_01.png` (or run **3. Batch Processing** on the `examples/` folder) — see [docs/TUTORIAL.md](docs/TUTORIAL.md) for a 5-minute walkthrough.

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
│   ├── TUTORIAL.md                 # Full workflow guide & parameter reference
│   ├── METROLOGY.md                # Mathematical definitions & KDE reference
│   └── EXPORT_FORMAT.md            # Export file schemas & pandas examples
├── pysphero/
│   ├── models.py                   # JSON-serializable dataclasses
│   ├── image_io.py                 # RGB loading (Unicode-safe), TIFF/EXIF scale, ROI crop
│   ├── detection.py                # Preprocessing, Hough ALT, Watershed, NMS, border filter
│   ├── metrology.py                # Number & Volume metrics, Bayesian Blocks, bounded KDE
│   ├── plotting.py                 # Vectorized Matplotlib overlays & distribution plots
│   ├── export.py                   # CSV, JSON reports, and 600 dpi PNG export
│   ├── presets.py                  # Persistent calibration presets (OM/SEM/TEM)
│   └── gui/
│       ├── main_window.py          # Main PySide6 desktop window
│       ├── canvas.py               # Interactive Matplotlib canvases
│       └── batch_worker.py         # Background QThread workers
└── examples/
    └── generate_demo_images.py     # Synthetic microscopy test image generator
```

---

## Citation & License

- **License**: Released under the [MIT License](LICENSE).
- **Citation**: If you use PySphero in academic work, please use GitHub's **"Cite this repository"** button (powered by [CITATION.cff](CITATION.cff)).
