# Metrology & Statistical Reference

This document details the exact mathematical definitions used in **PySphero** (`pysphero/metrology.py`) so results can be verified and cited unambiguously in scientific publications.

---

## 1. Sub-Pixel Diameter Conversion

Both detection engines preserve continuous floating-point radii $r_i$ (in pixels) without integer truncation:
- **Circular Hough ALT**: directly uses the floating-point radii returned by `cv.HOUGH_GRADIENT_ALT`.
- **Watershed**: computes the area-equivalent circle radius from region pixel area $A_i$:
  $$r_i = \sqrt{\frac{A_i}{\pi}}$$

With spatial scale $s$ (in $\text{nm/px}$), each sphere's physical diameter in micrometers is:
$$d_i = \frac{2 \, r_i \, s}{1000} \quad [\mu\text{m}]$$

---

## 2. Number-Weighted Metrics ($D_n$)

Given $N$ valid (non-border-excluded) particles with diameters $d_1, \dots, d_N > 0$:

- **Arithmetic mean diameter**:
  $$d_{\text{mean}} = \frac{1}{N} \sum_{i=1}^{N} d_i$$
- **Sample standard deviation** (`ddof=1` for $N > 1$, `0` for $N = 1$):
  $$\sigma = \sqrt{\frac{1}{N - 1} \sum_{i=1}^{N} \left(d_i - d_{\text{mean}}\right)^2}$$
- **Coefficient of variation (CV %)**:
  $$\text{CV} = 100 \times \frac{\sigma}{d_{\text{mean}}}$$
- **Number percentiles ($D_{n10}, D_{n50}, D_{n90}$)**: 10th, 50th (median), and 90th linear-interpolated percentiles of $\{d_i\}$.
- **Number Span**:
  $$\text{Span}_n = \frac{D_{n90} - D_{n10}}{D_{n50}}$$

---

## 3. Volume-Weighted Metrics ($D_v$) & Moment Means

Because spherical volume scales as $V_i = \frac{\pi}{6} d_i^3 \propto d_i^3$, volume-weighted metrics assign weight $w_i = d_i^3$ to each sphere. These metrics are directly comparable to laser diffraction granulometry (e.g., Malvern Mastersizer).

- **Volume percentiles ($D_{v10}, D_{v50}, D_{v90}$)**:
  Sort particles so $d_{(1)} \le d_{(2)} \le \dots \le d_{(N)}$ with corresponding weights $w_{(k)} = d_{(k)}^3$ and total weight $W = \sum_{k=1}^{N} w_{(k)}$. Compute midpoint cumulative volume fractions:
  $$C_k = \frac{\left(\sum_{j=1}^{k} w_{(j)}\right) - 0.5 \, w_{(k)}}{W}$$
  and linearly interpolate $d_{(k)}$ at $C = 0.10, 0.50, 0.90$.
- **Volume Span**:
  $$\text{Span}_v = \frac{D_{v90} - D_{v10}}{D_{v50}}$$
- **Sauter mean diameter ($D[3,2]$)** — diameter of a sphere with the same volume-to-surface-area ratio as the entire sample (key in catalysis, sprays, and mass transfer):
  $$D[3,2] = \frac{\sum_{i=1}^{N} d_i^3}{\sum_{i=1}^{N} d_i^2}$$
  *(Specific surface area for density $\rho$: $S_m = \frac{6}{\rho \cdot D[3,2]}$.)*
- **De Brouckere mean diameter ($D[4,3]$)** — volume-weighted arithmetic mean diameter:
  $$D[4,3] = \frac{\sum_{i=1}^{N} d_i^4}{\sum_{i=1}^{N} d_i^3}$$

---

## 4. Shape Descriptors (Watershed Engine)

- **Circularity** (isoperimetric quotient, clamped to $[0, 1]$):
  $$C = \min\!\left(1, \, \frac{4 \pi A}{P^2}\right)$$
  where $A$ is region area and $P$ is region perimeter (`1.0` for a perfect disk).
- **Eccentricity**: eccentricity of the ellipse sharing the same second central moments as the region (`0.0` for a circle, approaching `1.0` for a thin line).

---

## 5. Border-Effect Exclusion

Spheres partially clipped by the ROI boundary have underestimated apparent areas or incomplete arcs. By default (`exclude_border = True`), any particle satisfying
$$x_i - r_i \le m \quad \text{or} \quad y_i - r_i \le m \quad \text{or} \quad x_i + r_i \ge W - m \quad \text{or} \quad y_i + r_i \ge H - m$$
(for ROI size $W \times H$ and margin $m$) is flagged as `excluded_border = True`, drawn in dashed style on the image, and omitted from all statistical metrics.

---

## 6. Adaptive Histograms & Positive-Support KDE ($d > 0$)

### Histograms
- **Bayesian Blocks** (Astropy) optimizes variable-width bin edges to capture sharp peaks and multimodal distributions.
- To prevent duplicate/tied diameters from creating pathological zero-width density spikes — and to keep execution fast (~10 ms) even for $N > 10\,000$ in batch mode — diameters are finely pre-grouped onto at most `200` unique levels `(u, counts)` before running `bayesian_blocks(u, counts, fitness="events")`. Any residual ultra-thin edge narrower than `1.5%` of the sample range is merged while preserving the rest of the adaptive Bayesian Blocks partition.
- Uniform-width alternatives are also available: **Freedman-Diaconis**, **Scott**, **Auto (NumPy)**, and **Sturges**.

### Positive-Support Kernel Density Estimation (KDE)
Standard Gaussian KDE assigns non-zero probability density to physically impossible negative diameters ($d \le 0$). PySphero provides two boundary-respecting methods (evaluated via `KDEpy.FFTKDE` with `scipy.stats.gaussian_kde` fallback):

1. **Log-space KDE (`boundary = "log"`, default)** — transforms $u_i = \ln(d_i)$, estimates the smooth density $f_U(u)$ on $\mathbb{R}$, and transforms back with the exact Jacobian:
   $$f_D(d) = \frac{f_U(\ln d)}{d}, \quad d > 0$$
   Strictly zero for $d \le 0$ and naturally suited to log-normal / right-skewed particle size distributions.
2. **Zero-reflection KDE (`boundary = "reflect"`)** — augments the sample with mirrored points $\{-d_i, +d_i\}$ and evaluates $f_D(d) = 2 \, f_{\text{ext}}(d)$ for $d \ge 0$.
3. **Weighted Silverman bandwidth**: for volume-weighted KDE ($w_i = d_i^3 / \sum d_j^3$), PySphero explicitly computes the weighted standard deviation, weighted IQR, and effective sample size $n_{\text{eff}} = 1 / \sum \tilde{w}_i^2$ for Silverman's rule:
   $$h_w = 0.9 \cdot \min\!\left(\sigma_w, \frac{\text{IQR}_w}{1.349}\right) \cdot n_{\text{eff}}^{-1/5}$$

---

## 7. Sample-Size Statistical Guidance

Following common granulometry practice (e.g., ISO 13322-1 for static image analysis), upper quantiles ($D_{n90}$ and especially volume-weighted $D_{v90}$, where a single large outlier carries $d^3$ weight) require sufficiently large counts to stabilize. PySphero displays a non-blocking warning whenever $N < N_{\min}$ (default `200`) and encourages aggregating multiple micrographs via **Batch Processing**.
