# Metrology & Statistical Reference

This document details the exact mathematical definitions used in **PySphero** (`pysphero/metrology.py`) so results can be verified and cited unambiguously in scientific publications.

---

## 1. Sub-Pixel Diameter Conversion & Refinement

All three detection engines preserve continuous floating-point radii $r_i$ (in pixels) without integer truncation:

- **Circular Hough ALT**: directly uses the floating-point radii returned by `cv.HOUGH_GRADIENT_ALT`.
- **EDCircles (NFA)**: uses the continuous circle radius $r$ (or area-equivalent geometric mean $r = \sqrt{a b}$ for near-circular ellipses satisfying $b/a \ge \alpha_{\min}$, controlled by `ed_min_aspect_ratio`) fitted to linked edge arcs validated by Helmholtz NFA.
- **Watershed v2**:
  - When **Taubin algebraic arc fit** is enabled, extracts the un-occluded outer boundary pixels of each segmented region (adjacent to true background, excluding straight inter-particle watershed cut chords) and fits a non-iterative algebraic Taubin circle $(x_c, y_c, r_i)$ with a $+0.5\text{ px}$ inner-boundary bias correction.
  - Otherwise (or if the visible outer arc is too short), falls back to the area-equivalent circle radius from region pixel area $A_i$:

    $$
    r_i = \sqrt{\frac{A_i}{\pi}}
    $$

- **Optional Sub-Pixel Radial Edge Refinement**: for any engine, evaluates the signed Scharr radial gradient profile across $M = 36$ angles over $\Delta r \in [-\Delta_{\max}, +\Delta_{\max}]$ and refines the peak radius via 3-point parabolic sub-pixel interpolation:

  $$
  g_r(\Delta r) = \left\lvert \frac{1}{M} \sum_{k=1}^{M} \left( G_x(\mathbf{p}_k) \cos \theta_k + G_y(\mathbf{p}_k) \sin \theta_k \right) \right\rvert
  $$

With spatial scale $s$ (in $\text{nm/px}$), each sphere's physical diameter in micrometers is:

$$
d_i = \frac{2 \, r_i \, s}{1000} \quad [\mu\text{m}]
$$

---

## 2. Number-Weighted Metrics ($D_n$)

Given $N$ valid (non-border-excluded) particles with diameters $d_1, \dots, d_N > 0$:

- **Arithmetic mean diameter**:

  $$
  d_{\text{mean}} = \frac{1}{N} \sum_{i=1}^{N} d_i
  $$

- **Sample standard deviation** (`ddof=1` for $N > 1$, `0` for $N = 1$):

  $$
  \sigma = \sqrt{\frac{1}{N - 1} \sum_{i=1}^{N} \left(d_i - d_{\text{mean}}\right)^2}
  $$

- **Coefficient of variation (CV %)**:

  $$
  \text{CV} = 100 \times \frac{\sigma}{d_{\text{mean}}}
  $$

- **Number percentiles** ($D_{n10}$, $D_{n50}$, $D_{n90}$): 10th, 50th (median), and 90th linear-interpolated percentiles of $\{d_i\}$.

- **Number Span**:

  $$
  \text{Span}_n = \frac{D_{n90} - D_{n10}}{D_{n50}}
  $$

---

## 3. Volume-Weighted Metrics ($D_v$) & Moment Means

Because spherical volume scales as $V_i = \frac{\pi}{6} d_i^3 \propto d_i^3$, volume-weighted metrics assign weight $w_i = d_i^3$ to each sphere. These metrics are directly comparable to laser diffraction granulometry (e.g., Malvern Mastersizer).

- **Volume percentiles** ($D_{v10}$, $D_{v50}$, $D_{v90}$): sort particles so $d_{(1)} \le d_{(2)} \le \dots \le d_{(N)}$ with corresponding weights $w_{(k)} = d_{(k)}^3$ and total weight $W = \sum_{k=1}^{N} w_{(k)}$. Compute midpoint cumulative volume fractions and linearly interpolate $d_{(k)}$ at $C = 0.10, 0.50, 0.90$:

  $$
  C_k = \frac{\left(\sum_{j=1}^{k} w_{(j)}\right) - 0.5 \, w_{(k)}}{W}
  $$

- **Volume Span**:

  $$
  \text{Span}_v = \frac{D_{v90} - D_{v10}}{D_{v50}}
  $$

- **Sauter mean diameter** ($D[3,2]$) — diameter of a sphere with the same volume-to-surface-area ratio as the entire sample (key in catalysis, sprays, and mass transfer; specific surface area for density $\rho$ is $S_m = 6 / (\rho \cdot D[3,2])$):

  $$
  D[3,2] = \frac{\sum_{i=1}^{N} d_i^3}{\sum_{i=1}^{N} d_i^2}
  $$

- **De Brouckere mean diameter** ($D[4,3]$) — volume-weighted arithmetic mean diameter:

  $$
  D[4,3] = \frac{\sum_{i=1}^{N} d_i^4}{\sum_{i=1}^{N} d_i^3}
  $$

---

## 4. Shape Descriptors (Watershed Engine)

- **Circularity** (isoperimetric quotient, clamped to $[0, 1]$, where $A$ is region area and $P$ is region perimeter; `1.0` for a perfect disk):

  $$
  C = \min\left(1, \, \frac{4 \pi A}{P^2}\right)
  $$

- **Eccentricity**: eccentricity of the ellipse sharing the same second central moments as the region (`0.0` for a circle, approaching `1.0` for a thin line).

---

## 5. Border-Effect Exclusion & ISO 13322-1 Miles-Lantuéjoul Correction

Spheres partially clipped by the ROI boundary have underestimated apparent areas or incomplete arcs. By default (`exclude_border = True`), any particle satisfying the following condition (for ROI size $W \times H$ and margin $m$) is flagged as `excluded_border = True`, drawn in dashed style on the image, and omitted from all statistical metrics:

$$
x_i - r_i \le m \quad \text{or} \quad y_i - r_i \le m \quad \text{or} \quad x_i + r_i \ge W - m \quad \text{or} \quad y_i + r_i \ge H - m
$$

### Miles-Lantuéjoul Edge-Sampling Bias Correction (ISO 13322-1)

Excluding border-touching particles introduces a geometric sampling bias: a sphere of pixel diameter $d_{\text{px},i} = 2 r_i$ must have its center inside the reduced interior box $(W - d_{\text{px},i}) \times (H - d_{\text{px},i})$ to remain fully inside the ROI, so larger spheres are excluded more frequently than smaller ones.

When **ISO 13322-1 Miles-Lantuéjoul border correction** (`use_miles_lantuejoul = True` with `exclude_border = True`) is enabled, PySphero assigns each valid particle its exact Horvitz-Thompson inverse-probability weight over the effective interior box $W_{\text{in}} = W - 2m$, $H_{\text{in}} = H - 2m$:

$$
w_i^{\text{ML}} = \frac{W_{\text{in}} \cdot H_{\text{in}}}{\max\left(1, \, W_{\text{in}} - d_{\text{px},i}\right) \cdot \max\left(1, \, H_{\text{in}} - d_{\text{px},i}\right)}
$$

With normalized weights $\tilde{w}_i = w_i^{\text{ML}} / \sum_{j=1}^{N} w_j^{\text{ML}}$:

- **Number-weighted mean & unbiased weighted standard deviation**:

  $$
  d_{\text{mean}} = \sum_{i=1}^{N} \tilde{w}_i d_i, \qquad \sigma = \sqrt{\frac{\sum_{i=1}^{N} \tilde{w}_i (d_i - d_{\text{mean}})^2}{1 - \sum_{i=1}^{N} \tilde{w}_i^2}}
  $$

- **Number percentiles** ($D_{n10}$, $D_{n50}$, $D_{n90}$), histograms, and Number KDE: weighted by $w_i^{\text{ML}}$.

- **Volume-weighted percentiles** ($D_{v10}$, $D_{v50}$, $D_{v90}$), histograms, Volume KDE, and moment means: weighted by $w_i^{\text{ML}} \, d_i^3$, with:

  $$
  D[3,2] = \frac{\sum_{i=1}^{N} w_i^{\text{ML}} d_i^3}{\sum_{i=1}^{N} w_i^{\text{ML}} d_i^2}, \qquad D[4,3] = \frac{\sum_{i=1}^{N} w_i^{\text{ML}} d_i^4}{\sum_{i=1}^{N} w_i^{\text{ML}} d_i^3}
  $$

---

## 6. Adaptive Histograms & Positive-Support KDE ($d > 0$)

### Histograms

- **Bayesian Blocks** (Astropy) optimizes variable-width bin edges to capture sharp peaks and multimodal distributions.
- To prevent duplicate/tied diameters from creating pathological zero-width density spikes — and to keep execution fast (~10 ms) even for $N > 10\,000$ in batch mode — diameters are finely pre-grouped onto at most `200` unique levels `(u, counts)` before running `bayesian_blocks(u, counts, fitness="events")`. Any residual ultra-thin edge narrower than `1.5%` of the sample range is merged while preserving the rest of the adaptive Bayesian Blocks partition.
- Uniform-width alternatives are also available: **Freedman-Diaconis**, **Scott**, **Auto (NumPy)**, and **Sturges**.

### Positive-Support Kernel Density Estimation (KDE)

Standard Gaussian KDE assigns non-zero probability density to physically impossible negative diameters ($d \le 0$). PySphero provides two boundary-respecting methods (evaluated via `KDEpy.FFTKDE` with `scipy.stats.gaussian_kde` fallback):

1. **Log-space KDE** (`boundary = "log"`, default) — transforms $u_i = \ln(d_i)$, estimates the smooth density $f_U(u)$ on $\mathbb{R}$, and transforms back with the exact Jacobian (strictly zero for $d \le 0$ and naturally suited to log-normal / right-skewed distributions):

   $$
   f_D(d) = \frac{f_U(\ln d)}{d}, \quad d > 0
   $$

2. **Zero-reflection KDE** (`boundary = "reflect"`) — computes the bandwidth on the original positive sample $d$ (avoiding mirror-inflated variance), augments the sample with mirrored points $\{-d_i, +d_i\}$, and evaluates $f_D(d) = 2 \, f_{\text{ext}}(d)$ for $d \ge 0$.

3. **Weighted Silverman bandwidth** — for volume-weighted KDE ($w_i = d_i^3 / \sum d_j^3$), PySphero explicitly computes the weighted standard deviation $\sigma_w$, weighted interquartile range $\text{IQR}_w$, and effective sample size $n_{\text{eff}} = 1 / \sum \tilde{w}_i^2$ for Silverman's rule:

   $$
   h_w = 0.9 \cdot \min\left(\sigma_w, \frac{\text{IQR}_w}{1.349}\right) \cdot n_{\text{eff}}^{-1/5}
   $$

---

## 7. Unsupervised Detection Quality Metrics (`A`, `C`, `Q`)

To provide objective feedback while manually tuning parameters or running **Auto-Tune**, PySphero computes three physics-based quality indicators on the **source channel** evaluated at a fixed Gaussian-derivative scale ($\sigma_g = 1.0\text{ px}$), independent of user denoising/sharpening (so heavy blurring cannot artificially inflate scores while raw SEM shot noise does not distort gradients):

- **Radial Alignment** ($A \in [0, 1]$): measures how consistently image gradients along each detected circle perimeter point radially inward or outward across $M = 36$ angles (higher $A$ indicates better center placement and radius accuracy on the true sphere boundary):

  $$
  A_i = \left\lvert \frac{1}{M} \sum_{k=1}^{M} \frac{\mathbf{g}(\mathbf{p}_{i,k}) \cdot \hat{\mathbf{u}}_k}{\lVert \mathbf{g}(\mathbf{p}_{i,k}) \rVert + \varepsilon} \right\rvert
  $$

- **Edge Coverage** ($C \in [0, 1]$): fraction of the perimeter supported by real gradient magnitudes above the propagated noise floor $\tau_{\text{edge}}$ (lower $C$ flags false-positive "ghost" circles drawn in noisy empty background):

  $$
  \hat{\sigma}_{\text{sm}} = \max\left(1.0, \, \frac{\hat{\sigma}_{\text{raw}}}{2\sqrt{\pi}\,\sigma_g}\right), \qquad \tau_{\text{edge}} = \max\left(4.0, \, 2.0 \, \hat{\sigma}_{\text{sm}}\right)
  $$

  $$
  C_i = \frac{1}{M} \sum_{k=1}^{M} \mathbf{1}\left(\lVert \mathbf{g}(\mathbf{p}_{i,k}) \rVert \ge \tau_{\text{edge}}\right)
  $$

- **Composite Quality Score** ($Q$): combines per-sphere quality $q_i = A_i \, C_i \, \tanh(\text{SNR}_i / 3)$ across all valid detections, rewarding well-supported spheres ($q_i \ge 0.25$) while penalizing weak false alarms ($q_i < 0.25$). When comparing parameter sets or engines on the **same ROI**, higher $Q$ indicates more true, accurately fitted spheres without introducing background false positives:

  $$
  Q = \sum_{q_i \ge 0.25} q_i - 1.5 \sum_{q_i < 0.25} (0.25 - q_i)
  $$

---

## 8. Sample-Size Statistical Guidance

Following common granulometry practice (e.g., ISO 13322-1 for static image analysis), upper quantiles ($D_{n90}$ and especially volume-weighted $D_{v90}$, where a single large outlier carries $d^3$ weight) require sufficiently large counts to stabilize. PySphero displays a non-blocking warning whenever $N < N_{\min}$ (default `200`) and encourages aggregating multiple micrographs via **Batch Processing**.
