# PySphero Tutorial & Parameter Reference

This guide walks through a complete analysis workflow in **PySphero** and documents every adjustable parameter in the application.

## Table of Contents

1. [Typical Workflow (5 Minutes)](#1-typical-workflow-5-minutes)
2. [Top Toolbar & Navigation](#2-top-toolbar--navigation)
3. [Tab 1 — Scale & ROI Parameters](#3-tab-1--scale--roi-parameters)
4. [Tab 2 — Preprocessing Parameters](#4-tab-2--preprocessing-parameters)
5. [Tab 3 — Detection & Post-Filtering Parameters](#5-tab-3--detection--post-filtering-parameters)
   - [Hough ALT vs. EDCircles vs. Watershed v2: Which Should I Pick?](#hough-alt-vs-edcircles-vs-watershed-v2-which-should-i-pick)
   - [Shared Size Bounds](#shared-size-bounds)
   - [Circular Hough ALT Parameters](#circular-hough-alt-parameters)
   - [EDCircles (NFA) Parameters](#edcircles-nfa-parameters)
   - [Watershed v2 Parameters](#watershed-v2-parameters)
   - [Post-Filtering & Sub-Pixel Refinement](#post-filtering--sub-pixel-refinement)
6. [Tab 4 — Stats & Distribution Parameters](#6-tab-4--stats--distribution-parameters)
7. [Interactive Tools & Circle Overlay Style](#7-interactive-tools--circle-overlay-style)
8. [Batch Processing Workflow](#8-batch-processing-workflow)
9. [Practical Tuning Recipes (OM, SEM, TEM)](#9-practical-tuning-recipes-om-sem-tem)

---

## 1. Typical Workflow (5 Minutes)

1. **Launch PySphero** (`launch.bat` on Windows or `python run.py`).
2. **Open a representative image**: drag & drop any micrograph (or saved parameter JSON) directly onto the welcome screen, press `Ctrl+O` (**Open**), or click **Try OM Example** / **Try SEM Example** on the welcome card to test immediately with `examples/OM_emulsion_droplets.bmp` or `examples/SEM_capsules.png`.
3. **Set the spatial scale** in the **Scale** tab: select a saved preset, click **Apply Metadata** if TIFF/ImageJ/OME resolution tags were detected, or click **Calibrate (2 clicks)** and measure the scale bar directly on the micrograph.
4. **Crop out scale bars or data banners**: click **Crop ROI** (or **Crop on Image** in the **Scale** tab) and drag any of the 4 side bars directly on the full image, then click **Apply Crop** (or press `Enter`) — or type exact values in **Crop top / bottom / left / right**.
5. **Tune Preprocessing & Detection** (or click **Auto-Tune…**, `Ctrl+T`) while inspecting the circles and live Quality Control table (`N`, `A`, `C`, `Q`) centered beneath the micrograph. Press `Space` at any time to toggle circle outlines, or check **Show preprocessed image (grayscale)** in the **Preproc.** tab.
6. **Refine manually (optional)**: switch to **Delete** or **Add Sphere** in the mode bar for edge cases.
7. **Scale up to a full sample**: once satisfied on 1–2 representative micrographs, open the **3. Batch Processing** tab, select the sample folder, and aggregate hundreds/thousands of spheres for statistically robust $D_{10}/D_{50}/D_{90}$ metrics.
8. **Export**: click **Export…** (`Ctrl+E`) or **Export Batch…** to save raw CSVs, JSON reports containing every exact parameter, and 600 dpi PNG plots.

---

## 2. Top Toolbar & Navigation

| Control | Shortcut / Behavior |
| --- | --- |
| **Open** | `Ctrl+O` (or drag & drop anywhere) — Opens `.bmp`, `.png`, `.tif`, `.tiff`, `.jpg`, `.jpeg` (including 16-bit microscopy TIFFs and Unicode paths). |
| **Prev / Next** | `←` / `→` — Steps directly to the previous or next image in the same folder using current parameters. |
| **Load parameters** | Opens directly in the `parameters/` folder to load a saved parameter profile (you can also drag & drop any `.json` profile or exported `*_report.json` file onto the window). |
| **Save parameters** | `Ctrl+S` — Saves all current scale, ROI, preprocessing, detection, metrology, and overlay/plot style parameters to a user-named JSON file inside `parameters/`. |
| **Auto-recompute** | When checked, automatically re-runs analysis in a background thread (`260 ms` debounce) whenever a parameter changes. Uncheck on very large images if you prefer to adjust several fields before clicking **Analyze**. |
| **Analyze** | Immediately triggers detection with the current parameters. |
| **Auto-Tune…** | `Ctrl+T` — Opens PySphero's unified physics-guided Auto-Tune wizard (3-stage Sobol exploration, full-resolution refinement, and local polish) to automatically optimize preprocessing, detection engine, and parameters using the exact same `A`, `C`, `Q` quality score shown in Tab 1. |
| **Export…** | `Ctrl+E` — Exports raw particle data, a full JSON report, a combined annotated figure, and a 600 dpi distribution figure. See [EXPORT_FORMAT.md](EXPORT_FORMAT.md). |
| **Light / Dark theme toggle** | Moon/Sun icon on the far right — Switches instantaneously between PySphero's Light and Dark desktop themes while keeping scientific Matplotlib plots crisp and publication-ready. |

---

## 3. Tab 1 — Scale & ROI Parameters

### Spatial Calibration (`nm` / `µm` / `mm` per pixel)

| Parameter | Default | Range | Description & Guidance |
| --- | --- | --- | --- |
| **Scale unit** | `Micrometers (µm)` | `Nanometers (nm)`, `Micrometers (µm)`, `Millimeters (mm)` | Selects the physical length unit for the active scale, 2-click scale bar calibration, distribution axes, metrics box, and tables. Switching units converts values instantaneously without re-running detection. |
| **Calibration preset** | `Custom` | User-defined list | Dropdown of saved microscope calibrations (OM objectives, SEM/TEM magnifications). Stored persistently in `~/.pysphero_presets.json`. |
| **+ Save Preset / Delete** | — | — | Saves the current **Active scale** under a custom name (e.g., `SEM 1000x`, `Zeiss 20x`) or removes the selected preset. |
| **Active scale** | `0.69417 µm/px` (`694.17 nm/px`) | Unit-dependent (down to `0.001 nm/px`) | Pixel size in the chosen unit per pixel. Used to convert radius $r_{\text{px}}$ to physical diameter. Supports high-magnification TEM (`nm`), OM/SEM (`µm`), and macro photography (`mm`). |
| **Apply Metadata** | Auto-enabled if detected | — | Applies spatial calibration read automatically from ImageJ `ImageDescription`, OME-TIFF `PhysicalSizeX`, or non-screen-default TIFF/EXIF `XResolution` tags. |
| **Calibrate (2 clicks)** | — | Interactive | Automatically deactivates any active Zoom/Pan tool while preserving your current zoomed view. Click both endpoints of a known scale bar, enter its physical length in the selected **Scale unit**, and PySphero computes the scale automatically. |

### ROI Cropping

| Parameter | Default | Range | Description & Guidance |
| --- | --- | --- | --- |
| **Crop top / bottom / left / right** | `0 px` | `0` – `10000 px` | Number of pixels removed from each edge before analysis. **Crop bottom** is especially useful to remove SEM/TEM metadata bars or optical scale bar overlays so they never trigger false detections. |
| **Crop on Image** | — | Interactive | Enters **Crop ROI** mode on the full uncropped image with 4 draggable cyan edge bars and shaded excluded regions. Drag any bar to adjust margins live, then click **Apply Crop** (`Enter`) or **Cancel** (`Esc`). |
| **Reset ROI** | — | — | Resets all four crop margins to `0 px`. |

> **Safety guard:** If crop margins exceed image dimensions, PySphero displays a warning and safely falls back to the full image.

---

## 4. Tab 2 — Preprocessing Parameters

Preprocessing runs in this exact order: **Color Channel → Invert → Background Correction → Percentile Contrast Stretch & Gamma → CLAHE → Denoising → Unsharp Mask**.

Check **Show preprocessed image (grayscale)** at the top of the tab at any time to inspect the exact grayscale image fed into the detector.

### Channel & Background Correction

| Parameter | Default | Options / Range | Description & Guidance |
| --- | --- | --- | --- |
| **Color channel** | `Grayscale (luminance)` | `Gray`, `R`, `G`, `B`, `HSV-S`, `HSV-V` | Extracts a single color channel before processing. Very effective on color optical micrographs, fluorescence images, stained samples, or macro photos where one channel carries much higher contrast than grayscale luminance. |
| **Invert intensity (255 - I)** | Off | Checked / Unchecked | Inverts image intensity. Useful for switching between brightfield (dark spheres on bright background) and darkfield / SEM secondary-electron images (bright spheres on dark background). |
| **Background** | `None` | `None`, `Gaussian flat-field division`, `Rolling ball (bright bg)`, `Rolling ball (dark bg)`, `White top-hat`, `Black-hat` | Corrects uneven illumination or shading across the field of view:<br>• **Gaussian flat-field division**: divides the image by a heavily blurred background estimate — ideal for optical vignetting or SEM shading without changing polarity.<br>• **Rolling ball (bright background — OM/TEM)**: ImageJ-style rolling-ball subtraction keeping dark spheres on a uniform bright background (downscaled internally for speed).<br>• **Rolling ball (dark background — SEM/darkfield)**: ImageJ-style rolling-ball subtraction keeping bright spheres on a uniform dark background.<br>• **White top-hat**: isolates **bright** spheres smaller than *Background radius* on an uneven dark background.<br>• **Black-hat**: isolates **dark** spheres smaller than *Background radius* on an uneven bright background (outputs bright particles on a dark background). |
| **Background radius** | `51 px` | `5` – `301 px` (odd) | Spatial scale of background estimation. Set this **larger than your largest sphere diameter** (`2×` to `3×` max diameter) so large spheres are not absorbed into the background. |

### Contrast Stretch, Gamma & CLAHE

| Parameter | Default | Range | Description & Guidance |
| --- | --- | --- | --- |
| **Percentile contrast stretching** | Off | Checked / Unchecked | Linearly rescales pixel intensities between **Low percentile** and **High percentile** to `[0, 255]`. Ideal for low-contrast TEM/OM micrographs or 16-bit TIFFs containing outlier hot pixels, without introducing local CLAHE halos. |
| **Low / High percentile** | `1.0%` / `99.0%` | `0.0–49.0%` / `50.0–100.0%` | Clipping percentiles for contrast stretching. |
| **Gamma (γ)** | `1.00` | `0.10` – `5.00` | Non-linear tone adjustment (`< 1` brightens dark midtones, `> 1` darkens bright midtones, `1.00` = disabled). |
| **Enable CLAHE (local adaptive contrast)** | Off | Checked / Unchecked | Contrast Limited Adaptive Histogram Equalization. Enhances faint particle edges when contrast varies locally across the image. |
| **CLAHE clip limit** | `2.0` | `0.2` – `20.0` | Contrast amplification cap. Start between `1.5` and `3.0`. |
| **CLAHE tile grid** | `8` | `2` – `32` | Number of local tiles per axis (`8` = 8×8 grid). |

### Denoising & Edge Sharpening

| Parameter | Default | Options / Range | Description & Guidance |
| --- | --- | --- | --- |
| **Denoising filter** | `Median` | `Median`, `Gaussian`, `Bilateral`, `None` | Reduces noise before edge or threshold detection:<br>• **Median**: preserves sharp circular edges while removing impulse noise (recommended default).<br>• **Gaussian**: smooth isotropic blur.<br>• **Bilateral (edge-preserving, SEM/TEM)**: smooths noisy grain interiors and background **while keeping sharp circular edges intact** — ideal for noisy SEM/TEM micrographs.<br>• **None**: recommended when measuring very small spheres (`radius < 4 px`). |
| **Kernel size** | `5 px` | `3` – `31 px` (odd) | Filter kernel diameter in pixels (capped at `15 px` for Bilateral to remain fast). |
| **Bilateral σ color** | `35.0` | `1.0` – `200.0` | Intensity similarity threshold for Bilateral filtering (larger = stronger smoothing of flat areas). |
| **Bilateral σ space** | `5.0` | `1.0` – `50.0` | Spatial spread in pixels for Bilateral filtering. |
| **Enable Unsharp Mask (sharpen edges)** | Off | Checked / Unchecked | Enhances edge contrast (`I + amount × (I - GaussianBlur(I))`) — particularly effective on slightly out-of-focus optical micrographs before Hough detection. |
| **Unsharp radius (σ)** | `2.0 px` | `0.3` – `15.0 px` | Gaussian blur scale of the unsharp mask. |
| **Unsharp amount** | `1.00` | `0.10` – `5.00` | Sharpening strength (`0.5–1.5` is usually plenty). |
| **Reset Preprocessing Defaults** | — | Button | Restores all preprocessing controls to their clean defaults. |

---

## 5. Tab 3 — Detection & Post-Filtering Parameters

### Automated Parameter Tuning (Auto-Tune)

Click **Auto-Tune…** in the top toolbar to let PySphero automatically diagnose your micrograph (block-wise noise floor, illumination shading, gradient-sign physical polarity, and characteristic sphere radius range) and run a **strictly stateless, unified 3-stage optimizer** maximizing the exact same physics-based quality score `Q` displayed in Tab 1. Spatial scale, ROI crop, and Stats/Style settings are never modified.

| Stage | Strategy | Purpose |
| --- | --- | --- |
| **1. Global Exploration** | Stratified **Sobol** quasi-random search jointly sampling coupled preprocessing & engine parameters across every engine (shared LRU preprocessing cache; optional full-kernel-scaled multi-res screening on `> 3.0 MP` images with top-4 full-res verification per engine) | Fairly explores all engines without judging any engine on a single fixed default |
| **2. Full-Res Refinement** | Coupled 2D grids around correlated pairs + **bidirectional radius-bounds optimization** (both widening bimodal tails and tightening noisy/aggregate bounds) + joint engine, preprocessing (`CLAHE` + `Stretch` combinable), and instant post-filter sweeps | Escapes coupled local optima and optimizes preprocessing + thresholds together at 100% full resolution |
| **3. Continuous Local Polish** | Winner threshold re-adaptation + final bidirectional radius check + `±½-step` continuous fine-zoom and post-filter polish | Squeezes out final sub-pixel precision on the winning engine |

Before launching, you can restrict Auto-Tune to **Current engine only** or check **Keep my current Min/Max radius bounds**. When complete, a non-modal **Engine Podium** dialog lists the best configuration per engine (`N`, `A`, `C`, `Q`), strictly ordered by the unified `Q` column (matching Tab 1 identically). Click any row for instant live preview while zooming/panning freely, or click **Restore Previous Parameters** to undo in one click.

### Hough ALT vs. EDCircles vs. Watershed v2: Which Should I Pick?

| Criterion | Circular Hough ALT (sub-pixel) | EDCircles (a-contrario NFA) | Watershed v2 (Sauvola + H-maxima + Taubin) |
| --- | --- | --- | --- |
| **Best for** | Brightfield optical droplets with clean rings, isolated or lightly touching spheres | **Textured SEM spheres/capsules**, powders with partial occlusion, fast zero-hassle screening | Densely packed touching solid spheres, uneven shading, explicit circularity/eccentricity rejection |
| **Radius precision** | Sub-pixel gradient fit (pair with **Radial edge refinement** for brightfield Becke rings) | Continuous sub-pixel circle/ellipse fit directly on linked edge arcs | **Taubin algebraic circle fit** on un-occluded outer arcs (or area-equivalent $\sqrt{A/\pi}$) |
| **Shape filtering** | Implicitly favors circular contours (`param2`) | Helmholtz **NFA** statistical validation + **Min aspect ratio ($b/a$)** | Explicit **Circularity** and **Eccentricity** metrics per segmented region |
| **Speed (5 MP image)** | Moderate (~0.3–0.8 s) | **Very fast (~0.15–0.25 s)** | Fast (~0.2–0.5 s) |
| **Sensitivity to lighting** | Relies on edge gradients (tolerant to moderate shading) | Relies on continuous edge chains (very robust to shading & SEM texture) | Relies on foreground/background intensity (use **Sauvola** local thresholding or flat-field division) |

### Shared Size Bounds

| Parameter | Default | Range | Description & Guidance |
| --- | --- | --- | --- |
| **Min radius** | `3 px` | `1` – `500 px` | Minimum sphere radius to keep. Setting a realistic lower bound dramatically reduces noise false positives. |
| **Max radius** | `70 px` | `0` – `1000 px` | Maximum sphere radius to keep (`0` = no upper limit). Narrowing `[Min radius, Max radius]` improves both accuracy and speed. |

### Circular Hough ALT Parameters

Uses OpenCV's `cv.HOUGH_GRADIENT_ALT` (Scharr gradients + normalized circularity voting, preserving floating-point radii).

| Parameter | Default | Range | Description & Guidance |
| --- | --- | --- | --- |
| **minDist** | `14.0 px` | `1.0` – `1000.0 px` | Direct minimum center-to-center distance (in pixels) between two detected circles. Set slightly smaller than your smallest expected sphere diameter (`~1.5 × Min radius`). Too small → duplicate circles on the same sphere; too large → misses nearby neighbors. |
| **param1 (Canny)** | `300.0` | `10.0` – `1000.0` | Upper threshold for the internal Canny edge detector (lower threshold is half). Lower it (e.g., `100–200`) on low-contrast images; raise it (`300–500`) on noisy/textured backgrounds. |
| **param2 (perfection)** | `0.85` | `0.10` – `0.99` | Normalized circle perfection threshold (`1.0` = mathematically perfect circle). Values around `0.85–0.92` are very selective; lower to `0.70–0.82` to detect smaller, slightly deformed, or partially occluded spheres. |
| **dp (accumulator)** | `1.5` | `1.0` – `4.0` | Inverse ratio of accumulator resolution to image resolution. `1.5` is OpenCV's recommended default for `HOUGH_GRADIENT_ALT` (good balance of accuracy and speed). |

### EDCircles (NFA) Parameters

Uses OpenCV's `cv.ximgproc.createEdgeDrawing().detectEllipses()` — links continuous edge segments into circular/elliptical arcs and validates each candidate against background noise using the *a-contrario* Helmholtz Number of False Alarms (NFA) criterion.

| Parameter | Default | Range | Description & Guidance |
| --- | --- | --- | --- |
| **Parameter-Free mode** | Off | Checked / Unchecked | Automatically sets EdgeDrawing gradient & anchor thresholds. Convenient for clean optical images; leave **Off** on textured SEM micrographs for higher recall. |
| **Gradient threshold** | `20` | `1` – `200` | Minimum edge gradient magnitude (active when Parameter-Free mode is Off). Lower to `10–15` for faint spheres; raise to `25–40` on noisy backgrounds. |
| **Anchor threshold** | `4` | `0` – `100` | Anchor peak threshold controlling where edge chains start (typical: `2–8`). |
| **Helmholtz NFA validation** | On | Checked / Unchecked | Statistically rejects accidental circular alignments caused by noise. Keep **On** unless inspecting very low-contrast edge cases. |
| **Min aspect ratio (b/a)** | `0.78` | `0.30` – `1.00` | Minimum minor-to-major axis ratio for accepting near-circular ellipses as spheres (converted via geometric-mean radius $\sqrt{ab}$). Raise to `0.85–0.92` for strict sphericity. |

### Watershed v2 Parameters

Uses intensity thresholding (**Otsu / Sauvola / Adaptive / Manual**) → morphological opening → internal hole filling (handles optical center reflections) → Euclidean distance transform → **H-maxima** prominence (or fixed distance) seed markers → Watershed segmentation → `regionprops` shape filtering → optional **Taubin algebraic circle fit** on un-occluded outer arcs.

| Parameter | Default | Options / Range | Description & Guidance |
| --- | --- | --- | --- |
| **Thresholding** | `Automatic Otsu` | `Automatic Otsu`, `Sauvola local`, `Adaptive Gaussian`, `Manual threshold` | How foreground spheres are separated from the background:<br>• **Automatic Otsu**: global bimodal threshold (fast, great with uniform background).<br>• **Sauvola local (handles shading)**: computes a local threshold from mean and standard deviation per window — excels on uneven lighting and SEM shading.<br>• **Adaptive Gaussian**: Gaussian-weighted local mean minus offset $C$.<br>• **Manual threshold**: fixed grayscale cutoff (`0–255`). |
| **Dark objects on bright background** | On | Checked / Unchecked | Check for brightfield OM / TEM (dark particles on bright background). Uncheck for bright SEM particles on a dark stub, darkfield OM, or after `White top-hat`/`Black-hat` preprocessing. |
| **Sauvola window** | `51 px` | `3` – `251 px` (odd) | Local neighborhood size for Sauvola thresholding. Set to roughly `2×–3×` your typical sphere diameter. |
| **Sauvola k** | `0.15` | `0.01` – `1.00` | Sauvola sensitivity parameter $k$ (typical: `0.10–0.25`; lower captures fainter objects). |
| **Manual threshold (0-255)** | `128` | `0` – `255` | Cutoff intensity used only when **Thresholding** is set to `Manual threshold`. |
| **Adaptive block size** | `51 px` | `3` – `251 px` (odd) | Local neighborhood size used by `Adaptive Gaussian`. Should be larger than your typical sphere diameter. |
| **Adaptive offset C** | `5.0` | `-50.0` – `50.0` | Constant subtracted from the local weighted mean in `Adaptive Gaussian`. Increase to make segmentation stricter; decrease (or go negative) to capture fainter spheres. |
| **H-maxima prominence seeds** | On | Checked / Unchecked | Uses smoothed Euclidean distance transform + morphological `h_maxima` prominence instead of a fixed pixel peak distance — far less prone to over-splitting single spheres when sizes vary widely. |
| **H-maxima prominence** | `0.25` | `0.05` – `1.50` | Relative height $h = \max(1.5, r_{\min} \times h_{\text{rel}})$. Raise (`0.30–0.45`) to merge over-split particles; lower (`0.15–0.22`) to split tightly touching clusters. |
| **Min peak distance** | `10 px` | `1` – `200 px` | Minimum pixel distance between distance-transform peaks (used when **H-maxima** is unchecked). |
| **Morphological opening** | `1 px` | `0` – `15 px` | Disk radius for binary morphological opening before distance transform. Removes tiny speckles and thin bridges between touching particles (`0` = disabled). |
| **Min circularity** | `0.65` | `0.10` – `1.00` | Rejects non-circular shapes using $C = \frac{4\pi A}{P^2}$ (`1.0` = ideal disk). Raise to `0.75–0.85` to strictly reject fused agglomerates or irregular debris. |
| **Max eccentricity** | `0.75` | `0.10` – `1.00` | Rejects elongated objects (`0.0` = perfect circle, `1.0` = line segment). Lower to `0.50–0.65` to reject fibers, scratches, or poorly split doublets. |
| **Taubin algebraic arc fit** | On | Checked / Unchecked | Fits an exact algebraic circle (Taubin 1991) exclusively to each region's un-occluded outer boundary pixels (excluding straight watershed cut chords between touching spheres). Eliminates radius underestimation on dense clusters. |

### Post-Filtering & Sub-Pixel Refinement

Applied identically after Hough ALT, EDCircles, or Watershed v2:

| Parameter | Default | Range | Description & Guidance |
| --- | --- | --- | --- |
| **Sub-pixel radial edge refinement** | Off | Checked / Unchecked | Samples the signed Scharr radial gradient along 36 directions on a fine `~0.33 px` radial grid within each sphere's proportional trust region (`≤ 35%` of initial radius) and snaps only to a verified **interior local outer-boundary peak** via parabolic sub-pixel interpolation. Automatic outer-boundary polarity disambiguation prevents defocused brightfield droplets from snapping inward onto thick inner Becke rings and prevents artificial boundary-wall pileups. |
| **Refinement window (±)** | `2.5 px` | `0.5` – `8.0 px` | Maximum half-width of the radial search window around each initial radius (`±2.5 px` is a good default). |
| **Exclude spheres touching image borders** | On | Checked / Unchecked | Flags and excludes spheres clipped by the ROI edges from statistical metrics (prevents stereological edge bias). Excluded spheres remain visible in dashed style (`Border` color). |
| **Border margin** | `2 px` | `0` – `100 px` | Safety margin inside each ROI edge. Any circle whose perimeter comes within `Border margin` pixels of an edge is marked as border-excluded. |
| **Min local contrast** | `0.0` (off) | `0.0` – `200.0` | Filters out "ghost" circles detected in empty noisy background using unified bilinear contrast `max(|inner disk - outer ring|, |inner rim - outer ring|) ≥ threshold` (brightfield-aware for hollow-core optical droplets). Try `10`–`30` on noisy images. |
| **Max overlap (NMS)** | `0.35` | `0.05` – `1.00` | `cKDTree`-accelerated geometric non-maximum suppression based on intersection area divided by the smaller circle's area. Eliminates concentric false circles and duplicate detections (`1.0` = disabled). |

---

## 6. Tab 4 — Stats & Distribution Parameters

Changes in this tab **only re-render the distribution plot** (detection is not re-run).

| Parameter | Default | Options / Range | Description & Guidance |
| --- | --- | --- | --- |
| **Weighting** | `Number + Volume` | `Number + Volume`, `Number only (Dn)`, `Volume only (Dv)` | Displays number-weighted distribution ($D_n$), volume-weighted distribution ($D_v$, weighted by $d^3$ for comparison with laser diffraction), or both overlaid. |
| **Histogram bins** | `Bayesian Blocks` | `Bayesian Blocks`, `Freedman-Diaconis`, `Scott`, `Auto`, `Sturges` | Bin-edge strategy. **Bayesian Blocks** creates adaptive variable-width bins that match local density (great for multimodal samples, using tie-safe fine pre-grouping so it stays fast and spike-free at any sample size $N$). The active bin count is shown in the legend. |
| **KDE bandwidth** | `Silverman` | `Silverman (unimodal)`, `ISJ (multimodal)` | Kernel density bandwidth selector. Use **Silverman** for unimodal/broad distributions and **ISJ (Improved Sheather-Jones)** for multimodal distributions (e.g., bimodal powder blends). |
| **KDE boundary (d > 0)** | `Log-space` | `Log-space`, `Zero reflection`, `Standard` | Enforces physical positivity ($d > 0$) so the density curve never leaks into negative diameters. **Log-space** is recommended for right-skewed / log-normal particle distributions. See [METROLOGY.md](METROLOGY.md). |
| **ISO 13322-1 Miles-Lantuéjoul border correction** | Off | Checked / Unchecked | Weights every valid sphere by $w_i = \frac{W \cdot H}{(W - d_{\text{px},i})(H - d_{\text{px},i})}$ to compensate for the higher probability that large spheres touch the ROI border and get excluded. Active when *Exclude spheres touching image borders* is On; adds `[ISO ML]` to plots and summaries. Recommended whenever maximum sphere diameter exceeds ~5% of the field of view. |
| **Min sample warning N** | `200 obj.` | `10` – `5000 obj.` | Displays an alert badge when valid particle count $N$ is below this threshold (e.g., ISO 13322-1 recommends hundreds to thousands of particles to stabilize $D_{90}$ and $D_{v90}$). |

### Distribution Plot Style

Changes here update the distribution plot instantaneously (and are saved in JSON profiles and applied to 600 dpi PNG exports):

| Parameter | Default | Options / Range | Description & Guidance |
| --- | --- | --- | --- |
| **Text size** | `10.0 pt` | `6.0` – `20.0 pt` | Scales axis labels, ticks, legend, metrics box, and warning badge consistently for screen readability or publication figures. |
| **Curve colors (Number / Volume)** | Blue (`#1f77b4`) / Orange (`#e65100`) | Color picker | Customizes the histogram fill and KDE curve colors for the Number and Volume ($d^3$) distributions. |
| **Legend position** | `Upper left` | `Upper left`, `Upper right`, `Lower right`, `Lower left`, `Best (auto)`, `Hidden` | Moves or hides the histogram/KDE legend (top-aligned with the Metrics box across all window sizes and export DPIs). |
| **Metrics box** | `Upper right` | `Upper right`, `Upper left`, `Lower right`, `Lower left`, `Hidden` | Moves or hides the overlaid summary metrics box (`N`, $d_{\text{mean}}$, $D_n$, $D_v$, $D[3,2]$, $D[4,3]$). |
| **Reset Plot Style** | — | Button | Restores default font size, colors, and box positions. |

---

## 7. Interactive Tools & Circle Overlay Style

Located at the top of **1. Visual Analysis**:

### Interactive Modes
- **Navigate**: default mode; use the vector Matplotlib toolbar icons (`Home`, `Back`, `Forward`, `Pan`, `Zoom`, `Save`) to zoom, pan, or reset view. Your current zoom level is preserved while tuning parameters on the same image.
- **Calibrate**: click the two ends of a scale bar → enter its real length in the selected **Scale unit** → updates **Active scale**.
- **Crop ROI**: displays the full uncropped micrograph with 4 draggable edge bars (with centered grab handles and shaded excluded zones); adjust any side live, then click **Apply Crop** (or press `Enter`) to confirm, or **Cancel** (`Esc`) to restore the previous ROI.
- **Delete**: click inside or near any false positive circle to remove it and immediately recalculate metrics.
- **Add Sphere**: click at the center of a missed sphere and drag outward to its boundary to add a manual sub-pixel measurement (tagged `source = manual` in CSV exports).
- **Reset Edits**: re-runs automatic detection and clears manual additions/deletions.

### Live Detection & Quality Control Table (`N`, `Border`, `A`, `C`, `Q`)
Directly beneath and centered with the annotated micrograph in **1. Visual Analysis** (and with full descriptions in **2. Metrics & Particles**), PySphero displays a compact **Current vs. Previous** table with semantic color-coded indicators whenever you adjust parameters:
- **Valid Spheres (`N`) & Border Excluded**: active particle count (including manual additions) and border-clipped spheres.
- **`A` (Radial Alignment, `0–1`)**: magnitude-weighted bilinear gradient alignment along circle boundaries (`> 0.75` is strong; watch it climb when enabling *Sub-pixel radial edge refinement* on brightfield droplets).
- **`C` (Edge Coverage, `0–1`)**: smooth Hill edge support above the adaptive noise/contrast floor (drops if background noise triggers ghost circles).
- **`Q` (Unified Quality Score)**: smooth $C^\infty$ composite score combining `A`, `C`, 6-of-8 octant angular isotropy (rejects aggregates & partial arcs while tolerating touching neighbors), contrast SNR, and a spatial overlap conservation penalty. Identical to the score optimized by **Auto-Tune** — on the **same micrograph**, aim for higher `Q` together with high `A` and `C`.

### Circle Overlay Style (Instant In-Place Updates)
- **Valid / Border / Manual color swatch buttons**: open the native color picker for each sphere category.
- **Opacity (`0.05`–`1.00`)**: slider + spinbox adjusting circle stroke transparency in real time without re-running detection or re-rendering the histogram.
- **Width (`0.3`–`8.0 pt`)**: controls circle stroke thickness.
- **Circles**: toggles sphere circle outlines on or off in place (shortcut: `Space`, useful to inspect the raw micrograph cleanly).
- **Centers (+)**: toggles center crosshair markers on or off independently from circle outlines.
- **Reset**: restores the default high-visibility palette (`#39ff14`, `#ff9800`, `#00e5ff`, opacity `0.88`, linewidth `1.5 pt`, circles & centers visible).

---

## 8. Batch Processing Workflow

Use **3. Batch Processing** when a single micrograph does not contain enough spheres for reliable statistics (e.g., $N < 200$):

1. Calibrate and tune your parameters on 1–2 representative images in **1. Visual Analysis**.
2. Switch to **3. Batch Processing** and click **Select Image Folder…** (check **Include subfolders** if your dataset is nested).
3. Click **Run Batch (Current Parameters)**. Processing runs asynchronously in a background thread with a live progress bar and a **Cancel** button.
4. Review the **per-image table** and the **GLOBAL AGGREGATED** row, along with the combined distribution plot on the right.
5. **Double-click any image row** to immediately load that micrograph into **1. Visual Analysis** for visual QA.
6. Click **Export Batch…** to open the batch export selector and choose any combination of aggregated exports (600 dpi distribution, particles CSV, metrics CSV, JSON report) and/or per-image exports (individual distributions, particles CSVs, and metrics CSVs saved in a `per_image/` subfolder).

---

## 9. Practical Tuning Recipes (OM, SEM, TEM)

### Recipe A — Brightfield Optical Microscopy (droplets, microspheres, emulsions)
- **Scale**: preset or 2-click scale bar calibration; **Crop bottom** if a scale bar banner is present.
- **Preproc.**: `Background correction = Gaussian flat-field division` (if vignetted), `Denoising = Median (3–5 px)`.
- **Detection**: **Circular Hough ALT**, `param1 = 150–300`, `param2 = 0.78–0.88`, `minDist ≈ 1.5 × Min radius`.
- **Post-filter**: enable **Sub-pixel radial edge refinement** (`±2.5 px`) to eliminate brightfield dark-ring radius underestimation, `Exclude border = On`, `Max overlap (NMS) = 0.35`, `Min local contrast = 10–20` if noisy background causes false positives.

### Recipe B — SEM Metal Powders & Microcapsules (bright particles on dark stub)
- **Scale**: read from TIFF metadata or 2-click SEM scale bar; **Crop bottom** to remove the SEM info bar (`~60–140 px`).
- **Preproc.**: `Denoising = Bilateral (kernel 7–9 px, σ color 35–45, σ space 5–7)` to smooth surface texture while preserving crisp circular boundaries; optional `CLAHE (clip = 2.0)`.
- **Detection**:
  - **Best overall for SEM (recommended)**: **EDCircles (NFA)** (`Parameter-Free = Off`, `Gradient threshold = 20`, `Anchor threshold = 4`, `Helmholtz NFA = On`, `Min aspect ratio = 0.78`). Very fast and recovers heavily occluded spheres missed by Hough.
  - **Alternative for dense/touching solid powders**: **Watershed v2** with `Dark objects = Off`, `Sauvola local` thresholding (`window ≈ 2–3× diameter`, `k = 0.10–0.15`), `H-maxima = On`, `Taubin algebraic arc fit = On`, `Min circularity = 0.65–0.80`, `Max eccentricity = 0.65–0.75`.
- **Stats**: enable **Volume** weighting (`Dv10/Dv50/Dv90`, `D[4,3]`) to compare directly with laser diffraction granulometry (e.g., Mastersizer), and toggle **ISO 13322-1 Miles-Lantuéjoul** when large spheres are appreciable relative to image width.

### Recipe C — TEM Nanoparticles (dark spheres on bright carbon film)
- **Scale**: select **`Nanometers (nm)`** in **Scale unit** and set **Active scale** down to `0.05–2.0 nm/px` (all plots, metrics, and tables adapt automatically to `nm`).
- **Preproc.**: `Background correction = Rolling ball (bright bg)` or `Gaussian flat-field division`, `Denoising = Bilateral (5 px)` or `None` if particles are `< 6 px` in radius.
- **Detection**: **EDCircles (NFA)**, **Watershed v2** (`Dark objects = On`, `Sauvola local`, `Taubin fit = On`), or **Hough ALT** (`param2 = 0.75–0.82`).
- **Stats**: inspect **Sauter mean $D[3,2]$** for surface-area-related applications (catalysis).
