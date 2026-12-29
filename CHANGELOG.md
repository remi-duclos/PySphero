# Changelog

All notable changes to **PySphero** are documented in this file.

The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [0.6.0] - 2026-12-29

### Added
- **Modern Light & Dark UI Design System (`pysphero/gui/theme.py`, `pysphero/assets/icons/`)**:
  - Instant **Light / Dark theme toggle** in the top toolbar with cohesive slate/navy/teal palettes, synchronized `QPalette`, rounded cards, underline tabs, semantic action buttons (`Analyze`, `Auto-Tune…`, `Export…`), and slim scrollbars.
  - Zero-dependency inline 24×24 vector SVG icon library (rendered via `PySide6.QtSvg` at HiDPI 1×/2×) for all toolbar actions, segmented mode pills, and embedded Matplotlib navigation buttons (`Home`, `Back`, `Forward`, `Pan`, `Zoom`, `Save`), plus custom crisp chevron arrow SVGs on all spinboxes and dropdowns.
  - **Welcome Empty-State & Drag-and-Drop**: clean welcome dropzone shown before opening an image (with 1-click launchers for bundled OM & SEM examples), plus window-wide drag-and-drop for microscopy images and saved parameter JSON files.
  - **Keyboard Shortcuts**: `Ctrl+O` (Open), `Ctrl+S` (Save parameters), `Ctrl+T` (Auto-Tune), `Ctrl+E` (Export), `Space` (toggle circle outlines), `←` / `→` (previous/next image in folder), and `Enter` / `Esc` during interactive ROI cropping.
- **Interactive 4-Edge Draggable ROI Crop Mode (`pysphero/gui/canvas.py`, `pysphero/gui/main_window.py`)**:
  - Accessible from the segmented mode bar (**Crop ROI**) or from **Scale → ROI Cropping → Crop on Image**.
  - Displays the full uncropped image with 4 draggable cyan edge bars (with centered grab handles, hover highlight, resize cursors, and shaded excluded curtains) synchronized live with `Crop top / bottom / left / right`, plus **Apply Crop** (`Enter`) and **Cancel** (`Esc`).

### Changed
- **Visual Analysis Layout & Classic Scientific Figures (`pysphero/gui/main_window.py`, `pysphero/gui/canvas.py`, `pysphero/plotting.py`)**:
  - Restored classic publication-ready 4-spine white Matplotlib figures while keeping the clean, decluttered vector SVG navigation toolbars (with unused `Subplots` and `Customize` buttons hidden).
  - Dynamically sized the image canvas to the micrograph's aspect ratio so the **Detection & Quality Control table** (`Valid Spheres`, `Border Excluded`, `Alignment A`, `Coverage C`, `Quality Q`, with traffic-light semantic coloring) sits directly underneath and horizontally centered with the micrograph.
  - Redesigned the **Overlay** style bar with neutral circular color-swatch buttons (`Valid`, `Border`, `Manual`) and modernized segmented mode pills (`Navigate`, `Calibrate`, `Crop ROI`, `Delete`, `Add Sphere`).
  - Renamed toolbar actions to **Load parameters** and **Save parameters**, with refined spacing between `Auto-recompute` and `Analyze`.
  - Changed the default distribution **Legend position** to **`Upper left`** (`pysphero/models.py`, `pysphero/plotting.py`, `pysphero/gui/main_window.py`), and switched the **Metrics box** and low-sample warning badge to `matplotlib.offsetbox.AnchoredText` with identical point padding (`0.00 px` top-edge alignment with `ax.legend` across all window sizes, font sizes, and export DPIs).
  - Updated README screenshot to `docs/images/pysphero_screenshot.png` showcasing the v0.6.0 interface.

### Fixed
- **Qt Ampersand Mnemonic Rendering (`pysphero/gui/main_window.py`, `pysphero/gui/autotune_dialog.py`, `pysphero/gui/batch_export_dialog.py`)**: escaped literal `&` as `&&` in 9 tab, group-box, and checkbox titles (including `2. Metrics & Particles`), preventing Qt from hiding `&` and underlining the following space as `_`.
- **Dark-Mode Dialog & Scroll-Area Styling (`pysphero/gui/autotune_dialog.py`, `pysphero/gui/theme.py`)**: removed hardcoded light-only inline styles so Auto-Tune dialogs and sidebar scroll areas adapt cleanly in both Light and Dark modes.

## [0.5.0] - 2026-12-28

### Added
- **Customizable Batch Export Dialog (`pysphero/gui/batch_export_dialog.py`, `pysphero/export.py`)**: clicking **Export Batch…** now lets the user select any combination of **Aggregated** exports (600 dpi distribution PNG, particles CSV with `Image, ID, X (px), Y (px), Radius (px), Diameter, Border Excl`, metrics CSV with `Valid particle count, Border-excluded particles, Mean diameter, …`, and full JSON report) and **Per-Image** exports saved cleanly inside a `per_image/` subfolder (individual 600 dpi distributions, per-image particles CSVs, and per-image metrics CSVs, using UTF-8-BOM encoding and the active display unit for clean Excel import).
- **Unified Physics-Based Quality Engine (`pysphero/quality.py`)**: single source of truth shared identically by Tab 1 live metrics and Auto-Tune (`objective == quality_q`, eliminating any rank inversion in the Engine Podium):
  - **Block-wise robust noise estimation**: 15th percentile of $8 \times 8$ block Laplacian MADs (immune to densely packed monolayers where global median MAD measures particle edges instead of noise), combined with exact analytical Gaussian-Scharr noise propagation (`Rayleigh` tail floor) and median above-noise strong-edge scaling (immune to sparse images and isolated scale bars).
  - **Continuous bilinear sub-pixel sampling** across $M = 40$ angles (8 octants $\times$ 5 samples), eliminating integer nearest-neighbor (`np.rint`) aliasing on small spheres.
  - **Magnitude-weighted radial alignment ($A$)**, **smooth Hill edge coverage ($C$)**, **6-of-8 trimmed octant angular isotropy ($U$)** (tolerates up to $90^\circ$ of touching-neighbor occlusion while strictly rejecting false circles over multi-sphere aggregates or partial arcs), **$C^\infty$-smooth asymmetric softplus utility** (zero threshold jump discontinuities), and **sweep-line spatial overlap conservation penalty**.
  - **Unified vectorized bilinear local contrast (`compute_circles_contrast_batch`)**: brightfield-aware (`max(|inner disk - outer ring|, |inner rim - outer ring|)`) and shared identically by `detection.py` and `autotune.py`, guaranteeing exact bit-for-bit parity (`N`, `A`, `C`, `Q`) between Auto-Tune's Podium and Tab 1.
- **Modular Search Spaces & Stratified Sobol Sampling (`pysphero/autotune_spaces.py`)**:
  - Strictly stateless canonical parameter baseline (`make_clean_base_params`) so stale GUI widget values never leak into Auto-Tune.
  - Physical polarity detection refined from the outward radial gradient sign of high-quality probe circles (reliable even on >50%-packed monolayers).
  - Complete pixel-parameter scaling (`scale_params`) including blur kernels, bilateral spatial sigma, unsharp radius, radial search, and morphological opening radius during multi-resolution screening.
  - **Bidirectional radius-bounds optimization**: tests both widening (bimodal tails) and tightening (`min_radius_px` upwards with consistent `hough_min_dist` to cut noise tails; `max_radius_px` downwards to eliminate aggregate circles).

### Changed
- **Rebuilt Unified 3-Stage Auto-Tune (`pysphero/autotune.py`, `pysphero/gui/autotune_dialog.py`)**: replaced the monolithic 3-tier heuristic pipeline with a clean, single-mode 3-stage optimizer (**Stratified Sobol Global Exploration** with shared LRU preprocessing cache $\rightarrow$ **Full-Resolution Coupled Refinement** $\rightarrow$ **Continuous Local Polish**), using one reused `ThreadPoolExecutor`, a bounded thread-safe LRU cache (`maxsize = 24`), and a monotonic progress tracker.

### Performance
- **`cKDTree`-Accelerated Geometric NMS (`pysphero/detection.py`)**: replaced the exhaustive $O(N^2)$ Python overlap loop in `_suppress_overlaps` with `scipy.spatial.cKDTree.query_pairs()`, delivering mathematically identical output ~50–100× faster on micrographs with thousands of spheres.

### Fixed
- **Sub-Pixel Radial Edge Refinement (`pysphero/detection.py`)**:
  - Added **outer-boundary polarity disambiguation** with ensemble polarity consistency so slightly defocused brightfield droplets with thick Becke rings (or hollow SEM shells) snap cleanly to the true outer boundary instead of jumping inward onto the steeper inner core-to-ring edge.
  - Added **strict interior local-maximum verification** on a fine `~0.33 px` radial grid with a 1-step boundary probe, eliminating artificial small-diameter pileup spikes caused by clamping against `-max_dr` on brightfield diffraction halos, and discarding refined detections that fall outside `[min_r, max_r]` rather than clamping them onto `min_r`.
- **Watershed v2 Reliability (`pysphero/detection.py`)**:
  - Added Taubin outer-arc RMS circularity rejection (`max(1.5, 0.11 * r)`), preventing unsplit non-circular kidney blobs or clover aggregates from passing through via area-equivalent fallback.
  - Guarded `_detect_watershed` against 100%-foreground binary masks (`np.all(binary)`) and non-finite `cv.distanceTransform` values that could trigger a native crash in `skimage.morphology.h_maxima`.
- **Windows Taskbar Application Icon (`pysphero/assets/pysphero.ico`, `run.py`, `pysphero/gui/main_window.py`)**: regenerated native 32-bit BGRA BMP DIB multi-size `.ico`, moved `SetCurrentProcessExplicitAppUserModelID` before `PySide6` import, and set Win32 `WM_SETICON` / `SetClassLongPtrW` icons with clean `DestroyIcon` teardown.
- **GitHub Markdown Math Rendering (`docs/METROLOGY.md`)**: placed all `$$` display math delimiters at column 0 with surrounding blank lines so GitHub GFM renders every equation cleanly.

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
