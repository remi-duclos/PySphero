# Changelog

All notable changes to **PySphero** are documented in this file.

The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [0.4.0] - 2026-12-26

### Added
- **3-Tier Parallel Auto-Tune Engine (`pysphero/autotune.py`)**:
  - Accessible from the top toolbar (**Auto-Tune…**), running asynchronously in `AutoTuneWorker(QThread)` with live progress, dynamic resolution-aware ETA, and instant **Cancel**.
  - **Image Physics Diagnostics**: automatically estimates Laplacian-MAD noise floor, illumination shading, foreground polarity (dark vs. bright spheres), and characteristic sphere radius range `[min_r, max_r]` via a scale-free EDCircles probe (with EDT fallback). Never modifies spatial scale calibration, ROI crop, or stats/style preferences.
  - **Three Optimization Levels**:
    - **Fast**: image diagnostics + curated top presets per engine + radial refinement check.
    - **Thorough (Recommended)**: 6 preprocessing profiles (`Median 3`, `Gaussian 5`, `Bilateral`, `Flat-field`, `Rolling Ball`, `CLAHE`, with multi-resolution Phase 1 screening on images `> 1.8 MP`) + full-resolution coordinate ascent across expanded engine ranges (`hough_dp=1.0..2.0`, `param2=0.62..0.91`, `ed_grad=8..48`, Watershed `H-maxima` + `peak_local_max`) and instant cached post-filter sweeps (`aspect ratio`, decoupled `circularity`/`eccentricity`, `radial refinement`, `min_contrast`, `NMS overlap`).
    - **Complete**: 9 preprocessing profiles (adds `Top-hat / Black-hat`, `Percentile Contrast Stretch`, `Unsharp Mask`) + parallel 2D coupled-pair grids + competitive-engine pruning (`≥ 75%` of leader) + **Phase 3 Preprocessing Fine-Tuning** (`Background` + radius, `Gamma`, `Stretch 1–99% / 2–98%`, `CLAHE 1.5/2.5/4.0`, `Denoising` `None/Med/Gauss/Bilat`, `Unsharp` + core re-tuning) + **Phase 4 Local Fine-Zoom & Radius-Bounds Guard** (`±½-step` zoom around the winning continuous parameters plus bimodal radius-bound check).
  - **Flexible Scope & Constraints**: optimize across **All engines** or **Current engine only**, and optionally **Keep current Min/Max radius bounds**.
  - **Non-Modal Engine Podium Dialog (`AutoTuneResultDialog`)**: displays diagnostics and ranks the best configuration per engine (`N`, `A`, `C`, `Q`). Click any row to live-preview that engine directly on the main window while zooming/panning freely, or click **Restore Previous Parameters** for 1-click undo.
- **Automatic Context-Sensitive Control Disabling**: inactive conditional sub-parameters (and their labels) are automatically greyed out across *Preproc.*, *Detection*, and *Stats* tabs when their parent toggle/mode is off (`Background radius`, `Low/High percentile`, `CLAHE clip/tile`, `Kernel size`, `Bilateral σ`, `Unsharp radius/amount`, `EDCircles gradient/anchor`, `Watershed Sauvola/Manual/Adaptive/H-maxima/Min peak distance`, `Refinement window`, `Border margin`, and `ISO 13322-1 Miles-Lantuéjoul`).
- **Dedicated `parameters/` Directory for Saved JSON Profiles**: **Save Parameters JSON…** now defaults to `<project>/parameters/` (pre-filling `<image_name>_parameters.json` while letting the user pick any filename) and **Load Parameters JSON…** opens directly inside `parameters/`.
- **Compact Scrollbar-Free *Stats* Sidebar Tab**: sidebar comboboxes now adapt cleanly to the column width without triggering horizontal scrollbars.

## [0.3.0] - 2026-12-26

### Added
- **EDCircles (a-contrario NFA) Detection Engine**: integrated OpenCV `ximgproc.createEdgeDrawing().detectEllipses()` as a 3rd detection engine with Parameter-Free mode, manual gradient/anchor thresholds, Helmholtz NFA validation, and minimum aspect ratio ($b/a$) roundness filtering. Delivers fast (~180 ms on 5 MP micrographs) and highly accurate detection on textured **SEM** spheres and partially overlapping particles.
- **Universal Sub-Pixel Radial Edge Refinement** (`use_radial_refinement`, `radial_search_px`): optional post-detection step that samples the signed Scharr radial gradient across 36 angles and applies parabolic sub-pixel peak interpolation — correcting optical halo / Becke dark-ring radius underestimation on brightfield droplets across all engines.
- **Watershed v2 Upgrade**:
  - **Sauvola local thresholding** (`skimage.filters.threshold_sauvola`) for reliable segmentation under uneven lighting or SEM shading.
  - **H-maxima prominence seed detection** (`skimage.morphology.h_maxima` on lightly smoothed EDT) to prevent over-splitting noisy spheres without needing a fixed pixel peak distance.
  - **Taubin algebraic circle fitting** (`taubin_circle_fit`) restricted to each particle's un-occluded outer boundary arc, recovering exact sphere diameters even when touching neighbors create straight watershed cut chords.
- **ISO 13322-1 Miles-Lantuéjoul Border-Sampling Bias Correction** (`use_miles_lantuejoul`): optional checkbox in *Stats* weighting valid spheres by $w_i = \frac{W \cdot H}{(W - d_{\text{px},i})(H - d_{\text{px},i})}$ across Number and Volume metrics ($d_{\text{mean}}$, unbiased weighted $\sigma$, $D_n$, $D_v$, $D[3,2]$, $D[4,3]$), histograms, and bounded KDEs.
- **Live Unsupervised Detection Quality Metrics (`A`, `C`, `Q`) & Dedicated Visual QC Table**: computes radial gradient alignment $A \in [0, 1]$, edge coverage $C \in [0, 1]$, and composite quality score $Q$ on the unblurred source channel (preventing blur gaming). Displayed live (Current & Previous rows) alongside Valid Spheres ($N$) and Border Excluded counts in a dedicated compact **Detection & Quality Control table** directly beneath the micrograph in *1. Visual Analysis* (with top-aligned, title-free image and distribution canvases), in Tab 2 (*Metrics & Particles*), and in exported JSON reports.
- **Selectable Length Unit (`nm` / `µm` / `mm`)** in Tab 1 (*Scale*): converts the active scale spinbox (`nm/px`, `µm/px`, `mm/px`), calibration presets display, 2-click scale bar calibration dialog, distribution plot axes/metrics box, summary banners, and Tab 2/3 tables seamlessly while keeping canonical JSON/CSV compatibility.
- **Show/Hide Circles Toggle (`Circles`)** in the *Circle style* bar (instant in-place visibility toggle, independent from *Centers (+)*).
- **Distribution Plot Styling** in Tab 4 (*Stats*): customizable base text size (`6`–`20 pt`), Number & Volume curve/histogram colors, Legend position (`Lower right` / `Upper right` / `Upper left` / `Lower left` / `Best` / `Hidden`), Metrics box position (`Upper right` / `Upper left` / `Lower right` / `Lower left` / `Hidden`), and *Reset Plot Style* button (persisted in JSON profiles and applied to exported PNG figures).
- **Centered Filename Header** above both canvases in *1. Visual Analysis*.

### Changed
- Replaced `opencv-python>=4.9` with **`opencv-contrib-python>=4.9`** in `requirements.txt` and `pyproject.toml` to enable `cv2.ximgproc` EdgeDrawing / EDCircles (with graceful runtime fallback warning if `cv2.ximgproc` is absent).
- Streamlined the bottom summary banner in *1. Visual Analysis* to display only current granulometry values (keeping Current vs. Previous comparison in the QC table and Tab 2).

### Fixed
- **Image canvas Home button**: fixed Matplotlib's `NavigationToolbar2QT` Home action failing to return to full-image bounds after zooming, parameter updates (`ax.clear()` + `preserve_view=True`), ROI cropping, or switching images. The toolbar now restores the exact `(0, W) × (H, 0)` ROI bounds reliably and prevents `ax.plot` center markers from introducing autoscale margins.
- **Numeric Particle Table Sorting (Tab 2)**: replaced default string sorting on `tbl_particles` with numeric item comparison (`_NumericTableWidgetItem`) and ascending ID ordering so IDs (`1, 2, …, 10, …`), radii, diameters, and circularity sort numerically instead of lexicographically (`1, 10, 2`).
- **Calibrate (2 clicks) / Interactive Mode Tool Overlap**: entering *Calibrate (2 clicks)* (or *Delete* / *Add*) now automatically deactivates any active Matplotlib Zoom or Pan tool while preserving the current zoomed view, so clicking the scale bar never conflicts with navigation tools.
- **Exhaustive Numerical & Metrology Audit Fixes**:
  - **Mirror-reflection KDE (`boundary="reflect"`)**: bandwidth is now computed on the original positive sample $d$ instead of the mirrored array $[-d, +d]$ (eliminates severe ~3× peak flattening caused by mirror-inflated variance).
  - **Scale-invariant ISJ KDE bandwidth (`bw="ISJ"`)**: standardized input scale before calling `KDEpy`'s `improved_sheather_jones`, fixing an upstream numerical collapse when $\text{std}(x) < 10$ (affected all `log`-space and `mm`-unit ISJ KDEs).
  - **Log-space KDE grid & `mm` unit scaling**: `log`-space KDE now builds its evaluation grid directly in log-space (preventing FFT grid wastage when `d_min - 0.25*span <= 0`), and single-value histogram padding scales proportionally instead of using a fixed `0.5` floor.
  - **Watershed v2 Taubin fit `+0.5 px` boundary correction**: compensates for the `-0.5 px` inner-pixel-center offset of `find_boundaries(mode="inner")` (cutting radius error on synthetic disks from `~0.50 px` down to `< 0.08 px`) and caps EDT Gaussian smoothing sigma (`<= 4 px`) for large spheres.
  - **Miles-Lantuéjoul border margin & TIFF scale limits**: `miles_lantuejoul_weights()` now accounts for `border_margin_px` via effective inner box $(W - 2m) \times (H - 2m)$, and TIFF/OME metadata scale extraction now supports `mm` units and TEM/macro scales (`0.01 nm/px` – `10 mm/px`).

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
