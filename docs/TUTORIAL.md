# PySphero Tutorial & Parameter Reference

This guide walks through a complete analysis workflow in **PySphero** and documents every adjustable parameter in the application.

## Table of Contents

1. [Typical Workflow (5 Minutes)](#1-typical-workflow-5-minutes)
2. [Top Toolbar & Navigation](#2-top-toolbar--navigation)
3. [Tab 1 — Scale & ROI Parameters](#3-tab-1--scale--roi-parameters)
4. [Tab 2 — Preprocessing Parameters](#4-tab-2--preprocessing-parameters)
5. [Tab 3 — Detection & Post-Filtering Parameters](#5-tab-3--detection--post-filtering-parameters)
   - [Hough ALT vs. Watershed: Which Should I Pick?](#hough-alt-vs-watershed-which-should-i-pick)
   - [Shared Size Bounds](#shared-size-bounds)
   - [Circular Hough ALT Parameters](#circular-hough-alt-parameters)
   - [Watershed Parameters](#watershed-parameters)
   - [Post-Filtering & Artifact Rejection](#post-filtering--artifact-rejection)
6. [Tab 4 — Stats & Distribution Parameters](#6-tab-4--stats--distribution-parameters)
7. [Interactive Tools & Circle Overlay Style](#7-interactive-tools--circle-overlay-style)
8. [Batch Processing Workflow](#8-batch-processing-workflow)
9. [Practical Tuning Recipes (OM, SEM, TEM)](#9-practical-tuning-recipes-om-sem-tem)

---

## 1. Typical Workflow (5 Minutes)

1. **Launch PySphero** (`launch.bat` on Windows or `python run.py`).
2. **Open a representative image** (`Ctrl+O` or **Open Image…**). You can test immediately with `examples/OM_emulsion_droplets.bmp` or `examples/SEM_capsules.png`.
3. **Set the spatial scale** in the **Scale** tab: select a saved preset, click **Apply Metadata** if TIFF/ImageJ/OME resolution tags were detected, or click **Calibrate (2 clicks)** and measure the scale bar directly on the micrograph.
4. **Crop out scale bars or data banners** using **Crop bottom** (e.g., `100 px` on `OM_emulsion_droplets.bmp`, or the height of an SEM/TEM data bar).
5. **Tune Preprocessing & Detection** while inspecting the green circles on the left canvas. Toggle **Show preprocessed image (grayscale)** in the **Preproc.** tab if you need to see exactly what the detector receives.
6. **Refine manually (optional)**: switch to **Delete Particle (click)** or **Add Sphere (click+drag)** for edge cases.
7. **Scale up to a full sample**: once satisfied on 1–2 representative micrographs, open the **3. Batch Processing** tab, select the sample folder, and aggregate hundreds/thousands of spheres for statistically robust $D_{10}/D_{50}/D_{90}$ metrics.
8. **Export**: click **Export Results** (or **Export Batch…**) to save raw CSVs, JSON reports containing every exact parameter, and 600 dpi PNG plots.

---

## 2. Top Toolbar & Navigation

| Control | Shortcut / Behavior |
| --- | --- |
| **Open Image…** | `Ctrl+O` — Opens `.bmp`, `.png`, `.tif`, `.tiff`, `.jpg`, `.jpeg` (including 16-bit microscopy TIFFs and Unicode paths). |
| **◀ Previous / Next ▶** | Steps directly to the previous or next image in the same folder using current parameters. |
| **Load Parameters JSON…** | Loads a saved parameter profile — also accepts any previously exported `*_report.json` or `*_batch_report.json` file. |
| **Save Parameters JSON…** | Saves all current scale, ROI, preprocessing, detection, metrology, and circle style parameters to a JSON file for reproducible lab protocols. |
| **Auto-recompute** | When checked, automatically re-runs analysis in a background thread (`260 ms` debounce) whenever a parameter changes. Uncheck on very large images if you prefer to adjust several fields before clicking **Analyze Now**. |
| **Analyze Now** | Immediately triggers detection with the current parameters. |
| **Export Results (CSV + JSON + PNG)** | Exports raw particle data, a full JSON report, a combined annotated figure, and a 600 dpi distribution figure. See [EXPORT_FORMAT.md](EXPORT_FORMAT.md). |

---

## 3. Tab 1 — Scale & ROI Parameters

### Spatial Calibration (`nm / pixel`)

| Parameter | Default | Range | Description & Guidance |
| --- | --- | --- | --- |
| **Calibration preset** | `Custom` | User-defined list | Dropdown of saved microscope calibrations (OM objectives, SEM/TEM magnifications). Stored persistently in `~/.pysphero_presets.json`. |
| **+ Save Preset / Delete** | — | — | Saves the current **Active scale** under a custom name (e.g., `SEM 1000x`, `Zeiss 20x`) or removes the selected preset. |
| **Active scale** | `694.17 nm/px` | `0.001` – `100000.000 nm/px` | Pixel size in nanometers per pixel. Used to convert radius $r_{\text{px}}$ to diameter $d_{\mu\text{m}} = \frac{2 \cdot r_{\text{px}} \cdot \text{scale}}{1000}$. Supports high-magnification TEM down to `0.001 nm/px`. |
| **Apply Metadata** | Auto-enabled if detected | — | Applies spatial calibration read automatically from ImageJ `ImageDescription`, OME-TIFF `PhysicalSizeX`, or non-screen-default TIFF/EXIF `XResolution` tags. |
| **Calibrate (2 clicks)** | — | Interactive | Activates 2-point measurement on the image. Click both endpoints of a known scale bar, enter its physical length in **µm**, and PySphero computes `nm/px` automatically. |

### ROI Cropping

| Parameter | Default | Range | Description & Guidance |
| --- | --- | --- | --- |
| **Crop top / bottom / left / right** | `0 px` | `0` – `10000 px` | Number of pixels removed from each edge before analysis. **Crop bottom** is especially useful to remove SEM/TEM metadata bars or optical scale bar overlays so they never trigger false detections. |
| **Reset ROI (Full Image)** | — | — | Resets all four crop margins to `0 px`. |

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

### Hough ALT vs. Watershed: Which Should I Pick?

| Criterion | Circular Hough ALT (sub-pixel) | Watershed (Otsu/Adaptive + Circularity) |
| --- | --- | --- |
| **Best for** | Well-defined circular outlines, isolated or slightly overlapping spheres, transparent droplets with bright rings/highlights | Touching/clustered solid spheres, high particle density, rejecting irregular/elongated aggregates |
| **Radius precision** | Continuous sub-pixel floating-point fit from gradient orientations | Continuous equivalent-area radius $r = \sqrt{A/\pi}$ |
| **Shape filtering** | Implicitly favors circular contours (`param2`) | Explicit **Circularity** and **Eccentricity** metrics per object |
| **Sensitivity to lighting** | Relies on edge gradients (tolerant to moderate shading) | Relies on foreground/background intensity separation (use flat-field division or adaptive thresholding if shaded) |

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

### Watershed Parameters

Uses intensity thresholding → morphological opening → internal hole filling (handles optical center reflections) → Euclidean distance transform → peak markers → Watershed segmentation → `regionprops` filtering.

| Parameter | Default | Options / Range | Description & Guidance |
| --- | --- | --- | --- |
| **Thresholding** | `Automatic Otsu` | `Automatic Otsu`, `Adaptive Gaussian`, `Manual threshold` | How foreground spheres are separated from the background:<br>• **Automatic Otsu**: global bimodal threshold (fast, works great with uniform background).<br>• **Adaptive Gaussian**: local threshold per window (handles uneven lighting).<br>• **Manual threshold**: fixed grayscale cutoff (`0–255`). |
| **Dark objects on bright background** | On | Checked / Unchecked | Check for brightfield OM / TEM (dark particles on bright background). Uncheck for bright SEM particles on a dark stub, darkfield OM, or after `White top-hat`/`Black-hat` preprocessing. |
| **Manual threshold (0-255)** | `128` | `0` – `255` | Cutoff intensity used only when **Thresholding** is set to `Manual threshold`. |
| **Adaptive block size** | `51 px` | `3` – `251 px` (odd) | Local neighborhood size used by `Adaptive Gaussian`. Should be larger than your typical sphere diameter. |
| **Adaptive offset C** | `5.0` | `-50.0` – `50.0` | Constant subtracted from the local weighted mean in `Adaptive Gaussian`. Increase to make segmentation stricter; decrease (or go negative) to capture fainter spheres. |
| **Min peak distance** | `10 px` | `1` – `200 px` | Minimum distance between distance-transform peaks used to seed watershed basins. Too small → over-splits single spheres; too large → merges touching spheres. Start around `0.8–1.2 × Min radius`. |
| **Morphological opening** | `1 px` | `0` – `15 px` | Disk radius for binary morphological opening before distance transform. Removes tiny speckles and thin bridges between touching particles (`0` = disabled). |
| **Min circularity** | `0.65` | `0.10` – `1.00` | Rejects non-circular shapes using $C = \frac{4\pi A}{P^2}$ (`1.0` = ideal disk). Raise to `0.75–0.85` to strictly reject fused agglomerates or irregular debris. |
| **Max eccentricity** | `0.75` | `0.10` – `1.00` | Rejects elongated objects (`0.0` = perfect circle, `1.0` = line segment). Lower to `0.50–0.65` to reject fibers, scratches, or poorly split doublets. |

### Post-Filtering & Artifact Rejection

Applied identically after either Hough ALT or Watershed:

| Parameter | Default | Range | Description & Guidance |
| --- | --- | --- | --- |
| **Exclude spheres touching image borders** | On | Checked / Unchecked | Flags and excludes spheres clipped by the ROI edges from statistical metrics (prevents stereological edge bias). Excluded spheres remain visible in dashed style (`Border` color). |
| **Border margin** | `2 px` | `0` – `100 px` | Safety margin inside each ROI edge. Any circle whose perimeter comes within `Border margin` pixels of an edge is marked as border-excluded. |
| **Min local contrast** | `0.0` (off) | `0.0` – `200.0` | Filters out "ghost" circles detected in empty noisy background by requiring $\|\mu_{\text{inner disk}} - \mu_{\text{outer ring}}\| \ge \text{threshold}$. Try `10`–`30` on noisy images. |
| **Max overlap (NMS)** | `0.35` | `0.05` – `1.00` | Geometric non-maximum suppression based on intersection area divided by the smaller circle's area. Eliminates concentric false circles and duplicate detections (`1.0` = disabled). |

---

## 6. Tab 4 — Stats & Distribution Parameters

Changes in this tab **only re-render the distribution plot** (detection is not re-run).

| Parameter | Default | Options / Range | Description & Guidance |
| --- | --- | --- | --- |
| **Weighting** | `Number + Volume` | `Number + Volume`, `Number only (Dn)`, `Volume only (Dv)` | Displays number-weighted distribution ($D_n$), volume-weighted distribution ($D_v$, weighted by $d^3$ for comparison with laser diffraction), or both overlaid. |
| **Histogram bins** | `Bayesian Blocks` | `Bayesian Blocks`, `Freedman-Diaconis`, `Scott`, `Auto`, `Sturges` | Bin-edge strategy. **Bayesian Blocks** creates adaptive variable-width bins that match local density (great for multimodal samples, using tie-safe fine pre-grouping so it stays fast and spike-free at any sample size $N$). The active bin count is shown in the legend. |
| **KDE bandwidth** | `Silverman` | `Silverman (unimodal)`, `ISJ (multimodal)` | Kernel density bandwidth selector. Use **Silverman** for unimodal/broad distributions and **ISJ (Improved Sheather-Jones)** for multimodal distributions (e.g., bimodal powder blends). |
| **KDE boundary (d > 0)** | `Log-space` | `Log-space`, `Zero reflection`, `Standard` | Enforces physical positivity ($d > 0$) so the density curve never leaks into negative diameters. **Log-space** is recommended for right-skewed / log-normal particle distributions. See [METROLOGY.md](METROLOGY.md). |
| **Min sample warning N** | `200 obj.` | `10` – `5000 obj.` | Displays an alert badge when valid particle count $N$ is below this threshold (e.g., ISO 13322-1 recommends hundreds to thousands of particles to stabilize $D_{90}$ and $D_{v90}$). |

---

## 7. Interactive Tools & Circle Overlay Style

Located at the top of **1. Visual Analysis**:

### Interactive Modes
- **Navigate (Zoom/Pan)**: default mode; use the Matplotlib toolbar icons to zoom, pan, or reset view. Your current zoom level is preserved while tuning parameters on the same image.
- **Calibrate Scale (2 clicks)**: click the two ends of a scale bar → enter its real length in µm → updates **Active scale**.
- **Delete Particle (click)**: click inside or near any false positive circle to remove it and immediately recalculate metrics.
- **Add Sphere (click+drag)**: click at the center of a missed sphere and drag outward to its boundary to add a manual sub-pixel measurement (tagged `source = manual` in CSV exports).
- **Reset Edits**: re-runs automatic detection and clears manual additions/deletions.

### Circle Overlay Style (Instant In-Place Updates)
- **Valid / Border / Manual color buttons**: open the native color picker for each sphere category.
- **Opacity (`0.05`–`1.00`)**: slider + spinbox adjusting circle stroke transparency in real time without re-running detection or re-rendering the histogram.
- **Linewidth (`0.3`–`8.0 pt`)**: controls circle stroke thickness.
- **Centers (+)**: toggles center crosshair markers on or off.
- **Default Style**: restores the default high-visibility palette (`#39ff14`, `#ff9800`, `#00e5ff`, opacity `0.88`, linewidth `1.5 pt`).

---

## 8. Batch Processing Workflow

Use **3. Batch Processing** when a single micrograph does not contain enough spheres for reliable statistics (e.g., $N < 200$):

1. Calibrate and tune your parameters on 1–2 representative images in **1. Visual Analysis**.
2. Switch to **3. Batch Processing** and click **Select Image Folder…** (check **Include subfolders** if your dataset is nested).
3. Click **Run Batch (Current Parameters)**. Processing runs asynchronously in a background thread with a live progress bar and a **Cancel** button.
4. Review the **per-image table** and the **GLOBAL AGGREGATED** row, along with the combined distribution plot on the right.
5. **Double-click any image row** to immediately load that micrograph into **1. Visual Analysis** for visual QA.
6. Click **Export Batch…** to save the aggregated CSV, per-image summary CSV, JSON report, and 600 dpi histogram.

---

## 9. Practical Tuning Recipes (OM, SEM, TEM)

### Recipe A — Brightfield Optical Microscopy (droplets, microspheres, emulsions)
- **Scale**: preset or 2-click scale bar calibration; **Crop bottom** if a scale bar banner is present.
- **Preproc.**: `Background correction = Gaussian flat-field division` (if vignetted), `Denoising = Median (3–5 px)`.
- **Detection**: **Circular Hough ALT**, `param1 = 150–300`, `param2 = 0.80–0.88`, `minDist ≈ 1.5 × Min radius`.
- **Post-filter**: `Exclude border = On`, `Max overlap (NMS) = 0.35`, `Min local contrast = 10–20` if noisy background causes false positives.

### Recipe B — SEM Metal Powders (Additive Manufacturing, bright particles on dark stub)
- **Scale**: read from TIFF metadata or 2-click SEM scale bar; **Crop bottom** to remove the SEM info bar (`~60–140 px`).
- **Preproc.**: `Denoising = Gaussian` or `Median (3–5 px)`, optional `CLAHE (clip = 2.0)` for low-contrast spheres.
- **Detection**:
  - For well-dispersed powders: **Hough ALT** (`param1 = 120–250`, `param2 = 0.75–0.85`).
  - For dense/touching powders or filtering out satellites/agglomerates: **Watershed** with `Dark objects on bright background = Off`, `Otsu` or `Adaptive Gaussian`, `Min circularity = 0.72–0.82`, `Max eccentricity = 0.60–0.70`.
- **Stats**: enable **Volume** weighting (`Dv10/Dv50/Dv90`, `D[4,3]`) to compare directly with laser diffraction granulometry (e.g., Mastersizer).

### Recipe C — TEM Nanoparticles (dark spheres on bright carbon film)
- **Scale**: set **Active scale** down to `0.05–2.0 nm/px` (note: diameters are currently reported in µm; e.g., `0.025 µm = 25 nm`).
- **Preproc.**: `Background correction = Gaussian flat-field division` or `Black-hat`, `Denoising = Gaussian (3 px)` or `None` if particles are `< 6 px` in radius.
- **Detection**: **Watershed** (`Dark objects = On`, `Adaptive Gaussian`) or **Hough ALT** (`param2 = 0.75–0.82`).
- **Stats**: inspect **Sauter mean $D[3,2]$** for surface-area-related applications (catalysis).
