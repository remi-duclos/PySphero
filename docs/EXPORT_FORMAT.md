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

## 2. Batch Export Files

Clicking **Export Batch…** creates four files in the selected output folder (with `<stem>` equal to the batch folder name):

| File | Format | Contents |
| --- | --- | --- |
| `<stem>_batch_particles.csv` | UTF-8 CSV | All particles across all processed images, tagged with their source `image_name`. |
| `<stem>_per_image_summary.csv` | UTF-8 CSV | One summary row per image plus a final `GLOBAL_AGGREGATED` row. |
| `<stem>_batch_report.json` | JSON | App version, timestamp, global aggregated metrics, per-image metrics, exact `params`, and any file read errors. |
| `<stem>_batch_histogram_600dpi.png` | PNG (600 dpi) | Publication-ready global aggregated size distribution plot. |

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
