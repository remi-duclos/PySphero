# Export File Formats & Reproducibility

Every export in **PySphero** saves both **raw per-particle measurements** and the **exact analysis parameters** used to generate them, ensuring full scientific traceability.

---

## 1. Single-Image Export Files

Clicking **Export Results (CSV + JSON + PNG)** creates four files in the selected output folder (with `<stem>` equal to the input image filename without extension):

| File | Format | Contents |
| --- | --- | --- |
| `<stem>_particles.csv` | UTF-8 CSV (`,` delimiter) | One row per detected (or manually added) sphere, including border-excluded ones. |
| `<stem>_report.json` | JSON | App version, timestamp, image dimensions, ROI bounds, detected metadata scale, complete `metrics`, complete `params`, and warnings. |
| `<stem>_combined_figure.png` | PNG (200 dpi) | Side-by-side annotated micrograph (using your active circle style) and distribution plot. |
| `<stem>_histogram_600dpi.png` | PNG (600 dpi) | Publication-ready standalone distribution figure (histogram + KDE + metrics box). |

---

## 2. Selectable Batch Export Files

Clicking **Export Batch…** opens the **Export Batch Results** dialog where you can choose any combination of **Aggregated** and **Per-Image** exports (with `<stem>` equal to the batch folder name):

### Aggregated Data (All Images Combined)

| Option | File | Format | Contents |
| --- | --- | --- | --- |
| **Aggregated size distribution plot** | `<stem>_batch_histogram_600dpi.png` | PNG (600 dpi) | Publication-ready global aggregated size distribution plot. |
| **Aggregated particles CSV** | `<stem>_batch_particles.csv` | UTF-8-BOM CSV | All particles across all processed images: `Image`, `ID`, `X (px)`, `Y (px)`, `Radius (px)`, `Diameter (<unit>)`, `Border Excl`. |
| **Aggregated metrics CSV** | `<stem>_batch_metrics.csv` | UTF-8-BOM CSV | Two-column (`Metric`, `Value`) granulometry & QC table (`Valid particle count`, `Border-excluded particles`, `Mean diameter`, `σ`, `CV`, `Dn10/50/90`, `Dv10/50/90`, `D[3,2]`, `D[4,3]`, `A`, `C`, `Q`, ISO flag). |
| **Batch JSON report** | `<stem>_batch_report.json` | JSON | App version, timestamp, global aggregated metrics, per-image metrics, exact `params`, and any file read errors. |

### Per-Image Data (Saved in `per_image/` Subfolder)

| Option | File | Format | Contents |
| --- | --- | --- | --- |
| **Size distribution plot for each image** | `per_image/<image>_histogram_600dpi.png` | PNG (600 dpi) | Standalone distribution figure for each individual micrograph. |
| **Particles CSV for each image** | `per_image/<image>_particles.csv` | UTF-8-BOM CSV | Per-image particle list: `ID`, `X (px)`, `Y (px)`, `Radius (px)`, `Diameter (<unit>)`, `Border Excl`. |
| **Metrics CSV for each image** | `per_image/<image>_metrics.csv` | UTF-8-BOM CSV | Per-image `Metric`, `Value` granulometry & QC table. |

---

## 3. Particle CSV Schema

| Column | Type | Description |
| --- | --- | --- |
| `image_name` | string | Source image stem (without extension). |
| `id` | int | Unique particle identifier within the export. |
| `x_px`, `y_px` | float | Sub-pixel center coordinates in the cropped ROI frame (px). |
| `radius_px` | float | Sub-pixel sphere radius (px). |
| `diameter_um` | float | Physical sphere diameter (µm). |
| `circularity` | float / empty | $4\pi A / P^2$ for Watershed v2, aspect ratio $b/a$ for EDCircles, `1.0` for manual additions (empty for Hough ALT). |
| `eccentricity` | float / empty | Region/ellipse eccentricity (populated by Watershed v2, EDCircles, and manual additions). |
| `contrast` | float / empty | Local intensity contrast $\lvert\mu_{\text{inner}} - \mu_{\text{ring}}\rvert$ when computed. |
| `excluded_border` | `0` or `1` | `1` if the sphere touches the ROI border (excluded from stats when `exclude_border=True`). |
| `source` | string | `auto` (detector) or `manual` (user-added via click+drag). |

---

## 4. Reusing Saved Parameters

Any `<stem>_report.json`, `<stem>_batch_report.json`, or standalone parameter JSON saved via **Save Parameters JSON…** can be reloaded directly via **Load Parameters JSON…** to reproduce an exact lab protocol across sessions or collaborators.

---

## 5. Loading Exports in Python (`pandas`)

```python
import json
import pandas as pd

# Load raw particles and filter out border-excluded spheres
df = pd.read_csv("sample_batch_particles.csv")
valid = df[df["excluded_border"] == 0]
print(valid["diameter_um"].describe())

# Load full report & exact parameters
with open("sample_batch_report.json", encoding="utf-8") as f:
    report = json.load(f)

print("PySphero version:", report["app_version"])
print("Dv50 (um):", report["global_metrics"]["dv50_um"])
print("Scale (nm/px):", report["params"]["scale_nm_per_px"])
```
