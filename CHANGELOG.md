# Changelog

All notable changes to **PySphero** are documented in this file.

The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [0.2.1] - 2026-12-24

### Added
- **Official PySphero application icon & logo** (`pysphero/assets/pysphero.ico` multi-size `16`–`256 px` and `pysphero/assets/pysphero_logo.png`), wired into Qt window/application icon and Windows taskbar (`SetCurrentProcessExplicitAppUserModelID`).
- **README visual showcase**: centered logo header and real desktop UI screenshot (`docs/images/pysphero_screenshot.jpg`) showing automated detection of 1,886 emulsion droplets.
- **Anonymized real microscopy example images** in `examples/` (`OM_emulsion_droplets.bmp` and `SEM_capsules.png`), replacing the synthetic demo generator.

## [0.2.0] - 2026-12-24

### Added
- **Expanded Image Preprocessing Suite** (organized into 3 clear sections in the *Preproc.* tab + *Reset Preprocessing Defaults* button):
  - **Color channel extraction**: `Grayscale`, `Red (R)`, `Green (G)`, `Blue (B)`, `HSV Saturation (S)`, `HSV Value (V)` for color optical microscopy, fluorescence, and macroscopy.
  - **Rolling Ball background subtraction** (`scikit-image`, ImageJ-style) with separate **bright background (OM/TEM)** and **dark background (SEM/darkfield)** modes, downscaled internally for fast execution on large images.
  - **Robust percentile contrast stretching** (`Low %`–`High %`) and **Gamma correction ($\gamma$)** via fast 8-bit LUT.
  - **Edge-preserving Bilateral filter** (`cv.bilateralFilter`) with tunable `sigma color` and `sigma space` — ideal for noisy SEM and TEM micrographs without blurring sphere boundaries.
  - **Unsharp Mask edge sharpening** (`radius`, `amount`) for slightly out-of-focus micrographs.
- Added **Scott** bin-edge rule to *Histogram bins* and displayed the active bin count directly in the histogram legend.

### Fixed
- **Bayesian Blocks vs. Freedman-Diaconis histogram binning**: previously, near-duplicate diameters or `N > 600` caused the entire Bayesian Blocks partition to be discarded and silently fall back to Freedman-Diaconis. PySphero now pre-groups diameters onto at most 200 fine bins before calling `astropy.stats.bayesian_blocks(u, counts, fitness="events")` and merges only degenerate ultra-thin edges (`< 1.5%` of span) — yielding fast (~10 ms), tie-safe, truly adaptive Bayesian Blocks across all sample sizes.

## [0.1.2] - 2026-12-24

### Changed
- Replaced the full `PySide6` metapackage with **`PySide6-Essentials>=6.7`** in `requirements.txt` and `pyproject.toml`, cutting disk usage by ~450–500 MB (drops unused Chromium `PySide6-WebEngine`, `PySide6-Addons`, and `PySide6-Pdf`).
- Moved `pytest` to `[project.optional-dependencies] dev` in `pyproject.toml` so end users only install runtime dependencies.

### Added
- **Smart cross-platform launchers** (`launch.bat` for Windows, `launch.sh` for macOS/Linux):
  - Uses an existing `.venv` immediately if present;
  - Otherwise checks whether the user's active/system Python already has all required packages and launches directly with zero extra disk space;
  - If dependencies are missing, interactively offers creating an isolated `.venv` (recommended) or installing into the current Python environment.

## [0.1.1] - 2026-12-24

### Added
- **Circle overlay customization** directly in the Visual Analysis tab: customizable outline colors (valid, border-excluded, and manually added spheres), opacity slider + spinbox (`0.05`–`1.00`), linewidth (`0.3`–`8.0 pt`), center crosshair toggle, and reset button.
- Style settings are persisted in parameter JSON profiles, included in exported JSON reports (with `app_version`), and applied to exported combined PNG figures.
- Generalized calibration presets and UI copy for **optical microscopy (OM), electron microscopy (SEM/TEM), and calibrated macroscopy**, with scale precision down to `0.001 nm/px`.
- Complete English translation of code, UI, tests, and documentation under the **PySphero** brand (`pysphero` package), plus MIT `LICENSE`, `CITATION.cff`, and `docs/` guides.

### Performance
- Vectorized Matplotlib circle rendering via `PatchCollection` and vectorized center markers (~9.5× faster full redraw on 800+ spheres).
- Instant in-place overlay style updates (`update_overlay_style`) without re-rendering the background image or recomputing distributions (~22× faster opacity/color/linewidth changes) while preserving current zoom/pan.
- Non-blocking background `QThread` execution (`SingleImageWorker`) with request coalescing for single-image analysis.
- Lazy loading of the Metrics & Particles table (Tab 2 populated only when opened), bounding-box NMS pre-filtering, selective local contrast calculation, fast half-scale Gaussian background estimation on large images, and automatic Freedman-Diaconis fallback above `N = 600` for Bayesian Blocks.

## [0.1.0] - 2026-12-23

### Added
- Initial PySide6 desktop application replacing the legacy Jupyter notebook workflow.
- Sub-pixel `HOUGH_GRADIENT_ALT` circular detector and `scikit-image` Distance-Transform Watershed detector with circularity and eccentricity shape filtering.
- Configurable preprocessing (grayscale inversion, Gaussian flat-field division, top-hat/black-hat, CLAHE, median/Gaussian denoising, grayscale preview).
- Post-filtering: border-effect exclusion, local disk-vs-ring contrast threshold, geometric overlap NMS.
- Rigorous metrology: number-weighted ($D_n$, mean, $\sigma$, CV, Span) and volume-weighted ($D_v$, $D[3,2]$, $D[4,3]$, Span) metrics, Bayesian Blocks histograms, positive-support KDE (`log` / `reflect`, Silverman / ISJ), and sample-size warning ($N < 200$).
- Interactive tools: 2-click scale bar calibration, click-to-delete false positives, click-and-drag manual sphere addition, and sibling folder navigation.
- Multi-image asynchronous Batch mode with aggregated statistics and reproducible CSV / JSON / 600 dpi PNG exports.
