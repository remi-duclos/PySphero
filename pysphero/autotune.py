"""Principled, unified Auto-Tune optimizer for PySphero.

Architecture (cleanly separated across 3 focused modules):
- ``quality.py``: single unified, C-infinity smooth, bilinear physics quality metric
  (A, C, Q) shared identically by Tab 1 and Auto-Tune, with block-wise noise
  estimation, 6-of-8 octant angular isotropy, and spatial overlap conservation.
- ``autotune_spaces.py``: stateless canonical parameter baseline, robust diagnostics
  (with gradient-sign physical polarity), full-fidelity multi-resolution parameter
  scaling, stratified Sobol quasi-random space sampling, and bidirectional radius bounds.
- ``autotune.py`` (this file): single unified 3-stage optimizer:
    1. Stratified Sobol Global Exploration across coupled (preprocessing, engine) space
       (with optional full-kernel-scaled multi-res screening on >3.0 MP images, promoting
       top-4 per engine to 100% full resolution before any cross-engine comparison).
    2. Competitive Multi-Pass Joint Refinement (coupled 2D grid + bidirectional radius
       bounds + convergent multi-pass engine/preprocessing/post-filter search).
    3. Continuous Local Polish (+/- half-step continuous zoom + final post-filter polish
       on the winning engine).

Uses ONE reused ThreadPoolExecutor per run, ONE thread-safe bounded LRU preprocessing
cache, and a monotonic declarative progress tracker.
"""

from __future__ import annotations

import math
import os
import threading
import time
from collections import OrderedDict
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import Any

import cv2 as cv
import numpy as np

from .autotune_spaces import (
    ImageDiagnostics,
    build_coupled_2d_variants,
    build_engine_refinement_axes,
    build_local_polish_axes,
    build_post_filter_axes,
    build_preproc_refinement_axes,
    build_radius_bounds_variants,
    build_sobol_candidates,
    clone_params,
    diagnose_image,
    edcircles_available,
    format_preproc_label,
    make_clean_base_params,
    preproc_cache_key,
    scale_params,
)
from .detection import (
    _detect_edcircles,
    _detect_hough,
    _detect_watershed,
    _extract_channel,
    _suppress_overlaps,
    preprocess_image,
    refine_radii_subpixel,
)
from .models import DetectionParams
from .quality import ReferenceQualityField, compute_circles_contrast_batch

ProgressCallback = Callable[[int, int, str, float, float], None]
CancelCheck = Callable[[], bool]

# Relative wall-clock cost per evaluation used solely for smooth ETA weighting
_ENGINE_WORK_WEIGHT: dict[str, float] = {
    "edcircles": 0.45,
    "hough": 1.00,
    "watershed": 2.40,
}

# Limit concurrent scikit-image OpenMP/Cython calls to 2 threads to avoid OpenMP oversubscription
# while keeping OpenCV (Hough / EDCircles / filters) running at full parallelism.
_SKIMAGE_SEM = threading.Semaphore(2)


@dataclass
class AutoTuneCandidate:
    """One evaluated (preprocessing + engine + parameters) configuration."""

    label: str
    preproc_label: str
    detector: str
    params: DetectionParams
    count: int
    excluded_border_count: int
    alignment_a: float
    coverage_c: float
    quality_q: float
    objective: float
    elapsed_ms: float
    raw_dets: list[dict[str, Any]] | None = field(default=None, repr=False)


@dataclass
class AutoTuneResult:
    """Complete output of an Auto-Tune run, including the per-engine podium."""

    mode: str  # "complete" (unified single-tier pipeline)
    scope: str  # "all", "hough", "edcircles", "watershed"
    diagnostics: ImageDiagnostics
    winner: AutoTuneCandidate | None
    engine_podium: list[AutoTuneCandidate] = field(default_factory=list)
    total_tested: int = 0
    elapsed_s: float = 0.0
    canceled: bool = False


class _BoundedPreprocCache:
    """Thread-safe bounded LRU cache for preprocessed grayscale images."""

    def __init__(self, roi_rgb: np.ndarray, maxsize: int = 24) -> None:
        self._roi_rgb = roi_rgb
        self._maxsize = max(4, int(maxsize))
        self._lock = threading.Lock()
        self._cache: OrderedDict[tuple[Any, ...], np.ndarray] = OrderedDict()

    def get(self, params: DetectionParams) -> np.ndarray:
        key = preproc_cache_key(params)
        with self._lock:
            cached = self._cache.get(key)
            if cached is not None:
                self._cache.move_to_end(key)
                return cached
        # Compute outside cache lock so OpenCV filters run concurrently across threads;
        # serialize scikit-image rolling_ball (which uses OpenMP internally) to prevent crashes.
        if params.background_correction.startswith("rolling_ball"):
            with _SKIMAGE_SEM:
                gray = preprocess_image(self._roi_rgb, params)
        else:
            gray = preprocess_image(self._roi_rgb, params)
        with self._lock:
            existing = self._cache.get(key)
            if existing is not None:
                self._cache.move_to_end(key)
                return existing
            self._cache[key] = gray
            while len(self._cache) > self._maxsize:
                self._cache.popitem(last=False)
            return gray


class _ProgressTracker:
    """Monotonic, overflow-proof progress and ETA tracker."""

    def __init__(
        self,
        total_steps: int,
        work_total: float,
        t_start: float,
        progress_cb: ProgressCallback | None,
    ) -> None:
        self.done_steps = 0
        self.total_steps = max(1, int(total_steps))
        self.work_done = 0.0
        self.work_total = max(0.5, float(work_total))
        self._t_start = t_start
        self._t_work_start: float | None = None
        self._cb = progress_cb

    def start_work_clock(self) -> None:
        if self._t_work_start is None:
            self._t_work_start = time.perf_counter()

    def step(self, msg: str, work_weight: float = 1.0) -> None:
        self.done_steps += 1
        self.work_done += max(0.0, float(work_weight))
        self.emit(msg, finish=False)

    def release_unused(self, unused_steps: int, unused_work: float) -> None:
        if unused_steps > 0:
            self.total_steps = max(self.done_steps + 1, self.total_steps - int(unused_steps))
        if unused_work > 0.0:
            self.work_total = max(self.work_done + 0.05, self.work_total - float(unused_work))

    def emit(self, msg: str, finish: bool = False) -> None:
        if self._cb is None:
            return
        elapsed = time.perf_counter() - self._t_start
        if finish:
            self.total_steps = max(1, self.done_steps)
            self._cb(self.done_steps, self.total_steps, msg, elapsed, 0.0)
            return
        safe_done = min(self.done_steps, max(0, self.total_steps - 1))
        eta = -1.0
        if self._t_work_start is not None and self.work_done >= 0.8 and self.work_total > self.work_done:
            work_elapsed = max(0.05, time.perf_counter() - self._t_work_start)
            eta = work_elapsed * (self.work_total - self.work_done) / self.work_done
        self._cb(safe_done, self.total_steps, msg, elapsed, eta)


def estimate_autotune_seconds(
    roi_shape: tuple[int, int], mode: str = "complete", scope: str = "all"
) -> tuple[float, float]:
    """Return a realistic (min_s, max_s) wall-clock estimate calibrated on real 3-5 MP micrographs."""
    h, w = int(roi_shape[0]), int(roi_shape[1])
    mpix = max(0.15, (h * w) / 1_000_000.0)
    scale = (mpix / 3.5) ** 0.85
    n_engines = 3 if scope == "all" else 1
    if n_engines == 3:
        eng_factor = 1.0
    elif scope == "watershed":
        eng_factor = 0.55
    elif scope == "edcircles":
        eng_factor = 0.20
    else:
        eng_factor = 0.45

    lo = max(3.0, 40.0 * scale * eng_factor)
    hi = max(lo + 5.0, 240.0 * scale * eng_factor)
    return round(lo, 1), round(hi, 1)


def _postprocess_and_score(
    preproc_gray: np.ndarray,
    raw_dets_in: list[dict[str, Any]],
    params: DetectionParams,
    ref_field: ReferenceQualityField,
    t0: float,
    keep_raw_dets: bool = True,
) -> AutoTuneCandidate:
    """Apply post-filters and unified A/C/Q scoring identically to ``detection.analyze_image_array``."""
    # 1. Shape / aspect filter on cached raw detections
    if params.detector == "edcircles":
        min_asp = min(1.0, max(0.1, float(params.ed_min_aspect_ratio)))
        dets = [
            dict(d)
            for d in raw_dets_in
            if d.get("circularity") is None or float(d["circularity"]) >= min_asp
        ]
    elif params.detector == "watershed":
        min_circ = float(params.ws_min_circularity)
        max_ecc = float(params.ws_max_eccentricity)
        dets = [
            dict(d)
            for d in raw_dets_in
            if (d.get("circularity") is None or float(d["circularity"]) >= min_circ)
            and (d.get("eccentricity") is None or float(d["eccentricity"]) <= max_ecc)
        ]
    else:
        dets = [dict(d) for d in raw_dets_in]

    # 2. Optional sub-pixel radial refinement
    if params.use_radial_refinement and dets:
        min_r = max(1.0, float(params.min_radius_px))
        max_r = float(params.max_radius_px) if int(params.max_radius_px) > 0 else float("inf")
        if max_r < min_r:
            max_r = min_r + 1.0
        dets = refine_radii_subpixel(
            preproc_gray,
            dets,
            min_r=min_r,
            max_r=max_r,
            search_px=float(params.radial_search_px),
        )

    # 3. Unified vectorized contrast (always populated so NMS ordering matches detection.py 100%)
    min_c = max(0.0, float(params.min_contrast))
    filtered: list[dict[str, Any]] = []
    if dets:
        c_vals = compute_circles_contrast_batch(preproc_gray, dets)
        for d, cv_v in zip(dets, c_vals):
            cv_f = float(cv_v)
            d["contrast"] = cv_f
            if min_c > 0.0 and cv_f < min_c:
                continue
            filtered.append(d)

    # 4. Geometric NMS overlap suppression
    filtered = _suppress_overlaps(filtered, float(params.nms_max_overlap))

    # 5. Unified physics-based quality scoring (objective == score_q identically!)
    n_valid, n_border, mean_a, mean_c, score_q, obj = ref_field.score_detections(
        filtered,
        exclude_border=params.exclude_border,
        border_margin_px=params.border_margin_px,
    )
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    preproc_label = format_preproc_label(params)
    eng_names = {"hough": "Hough ALT", "edcircles": "EDCircles (NFA)", "watershed": "Watershed v2"}
    eng_txt = eng_names.get(params.detector, params.detector)
    rad_txt = " + Radial" if params.use_radial_refinement else ""
    full_label = f"{eng_txt}{rad_txt} ({preproc_label})"

    return AutoTuneCandidate(
        label=full_label,
        preproc_label=preproc_label,
        detector=params.detector,
        params=clone_params(params),
        count=n_valid,
        excluded_border_count=n_border,
        alignment_a=mean_a,
        coverage_c=mean_c,
        quality_q=score_q,
        objective=obj,
        elapsed_ms=elapsed_ms,
        raw_dets=raw_dets_in if keep_raw_dets else None,
    )


def _evaluate_candidate(
    preproc_gray: np.ndarray,
    params: DetectionParams,
    ref_field: ReferenceQualityField,
    keep_raw_dets: bool = True,
) -> AutoTuneCandidate:
    """Run one detector configuration with relaxed shape bounds for instant post-filter sweeps."""
    t0 = time.perf_counter()
    if params.detector == "edcircles":
        det_p = clone_params(params, ed_min_aspect_ratio=min(0.60, float(params.ed_min_aspect_ratio)))
        raw_dets, _ = _detect_edcircles(preproc_gray, det_p)
    elif params.detector == "watershed":
        det_p = clone_params(
            params,
            ws_min_circularity=min(0.55, float(params.ws_min_circularity)),
            ws_max_eccentricity=max(0.82, float(params.ws_max_eccentricity)),
        )
        with _SKIMAGE_SEM:
            raw_dets, _ = _detect_watershed(preproc_gray, det_p)
    else:
        raw_dets, _ = _detect_hough(preproc_gray, params)

    return _postprocess_and_score(
        preproc_gray=preproc_gray,
        raw_dets_in=raw_dets,
        params=params,
        ref_field=ref_field,
        t0=t0,
        keep_raw_dets=keep_raw_dets,
    )


def _param_signature(p: DetectionParams) -> tuple[Any, ...]:
    """Fast hashable signature for deduplicating evaluated DetectionParams."""
    return tuple(sorted(p.to_dict().items()))


def _run_axis_variants(
    best: AutoTuneCandidate,
    variants: list[dict[str, Any]],
    axis_label: str,
    stage_prefix: str,
    cache: _BoundedPreprocCache,
    ref_field: ReferenceQualityField,
    pool: ThreadPoolExecutor,
    tracker: _ProgressTracker,
    seen_sigs: set[tuple[Any, ...]],
    cancel_check: CancelCheck | None,
    post_only: bool = False,
    needs_preproc: bool = False,
) -> tuple[AutoTuneCandidate, int, bool]:
    """Generic single-implementation axis evaluator used by ALL refinement & polish stages.

    Returns ``(new_best, n_evaluated, was_canceled)``.
    """
    if cancel_check is not None and cancel_check():
        return best, 0, True

    det = best.detector
    w_det = _ENGINE_WORK_WEIGHT.get(det, 1.0)
    w_item = 0.05 if post_only else ((0.18 + w_det) if needs_preproc else w_det)

    todo: list[DetectionParams] = []
    for ov in variants:
        cp = clone_params(best.params, **ov)
        sig = _param_signature(cp)
        if sig not in seen_sigs:
            seen_sigs.add(sig)
            todo.append(cp)

    skipped = len(variants) - len(todo)
    if skipped > 0:
        tracker.release_unused(skipped, skipped * w_item)
    if not todo:
        return best, 0, False

    axis_best = best
    evaluated = 0
    canceled = False

    if post_only and best.raw_dets is not None:
        g_cur = cache.get(best.params)
        for cp in todo:
            if cancel_check is not None and cancel_check():
                canceled = True
                break
            cand = _postprocess_and_score(
                g_cur, best.raw_dets, cp, ref_field, time.perf_counter(), keep_raw_dets=False
            )
            evaluated += 1
            tracker.step(f"{stage_prefix} {det} ({axis_label})…", w_item)
            if cand.objective > axis_best.objective:
                cand.raw_dets = best.raw_dets
                axis_best = cand
    else:
        def _eval_one(cp: DetectionParams) -> AutoTuneCandidate:
            g_c = cache.get(cp)
            return _evaluate_candidate(g_c, cp, ref_field, keep_raw_dets=True)

        futs = [pool.submit(_eval_one, cp) for cp in todo]
        for fut in futs:
            if cancel_check is not None and cancel_check():
                canceled = True
                for f_r in futs:
                    f_r.cancel()
                break
            cand = fut.result()
            evaluated += 1
            tracker.step(f"{stage_prefix} {det} ({axis_label})…", w_item)
            if cand.objective > axis_best.objective:
                if axis_best is not best:
                    axis_best.raw_dets = None
                axis_best = cand
            else:
                cand.raw_dets = None

    if axis_best is not best:
        if axis_best.raw_dets is not best.raw_dets:
            best.raw_dets = None
        return axis_best, evaluated, canceled
    return best, evaluated, canceled


def _estimate_stage_budgets(
    engines: list[str],
    sobol_counts: dict[str, int],
    use_downscale: bool,
    keep_radius_bounds: bool,
    diag: ImageDiagnostics,
    clean_base: DetectionParams,
) -> tuple[int, float]:
    """Compute conservative upper-bound (steps, work_weight) across all 3 stages."""
    steps = 0
    work = 0.0

    # Stage 1: Sobol exploration (+ full-res promotion of top-4 per engine if downscaled)
    for eng in engines:
        w_e = _ENGINE_WORK_WEIGHT.get(eng, 1.0)
        n_s = sobol_counts[eng]
        if use_downscale:
            steps += n_s + 4
            work += n_s * (0.45 * w_e + 0.10) + 4 * (w_e + 0.18)
        else:
            steps += n_s
            work += n_s * (w_e + 0.18)

    # Stage 2: Competitive refinement (up to all engines in scope)
    post_axes = build_post_filter_axes()
    n_post = sum(len(vs) for _, _, vs in post_axes)
    w_post = n_post * 0.05
    n_rad = 0 if keep_radius_bounds else 5

    for eng in engines:
        w_e = _ENGINE_WORK_WEIGHT.get(eng, 1.0)
        n_2d = 10 if eng == "edcircles" else 9
        eng_axes = build_engine_refinement_axes(eng, clean_base, diag)
        n_eng_det = sum(len(vs) for _, po, vs in eng_axes if not po)
        n_eng_post = sum(len(vs) for _, po, vs in eng_axes if po)
        pp_axes = build_preproc_refinement_axes(clone_params(clean_base, detector=eng), diag)
        n_pp = sum(len(vs) for _, vs in pp_axes)

        # 2D coupled + radius bounds + 1 full joint pass (engine + preproc + post)
        eng_steps = n_2d + n_rad + n_eng_det + n_eng_post + n_pp + n_post
        eng_work = (
            (n_2d + n_rad + n_eng_det) * w_e
            + n_eng_post * 0.05
            + n_pp * (w_e + 0.18)
            + w_post
        )
        steps += eng_steps
        work += eng_work

    # Stage 3: Winner convergence pass (thresholds + post) + continuous local polish
    max_w = max((_ENGINE_WORK_WEIGHT.get(e, 1.0) for e in engines), default=1.0)
    steps += n_rad + 30
    work += (n_rad + 18) * max_w + 2 * (max_w + 0.18) + 10 * 0.05
    return steps, work


def run_autotune(
    roi_rgb: np.ndarray,
    base_params: DetectionParams,
    mode: str = "complete",
    scope: str = "all",
    keep_radius_bounds: bool = False,
    progress_cb: ProgressCallback | None = None,
    cancel_check: CancelCheck | None = None,
) -> AutoTuneResult:
    """Run PySphero's unified, mathematically grounded 3-stage Auto-Tune on an RGB ROI.

    Strictly preserves user scale calibration, display unit, ROI crop, color channel,
    border settings, and Stats/Style preferences. Never leaks stale UI parameters.
    """
    t_start = time.perf_counter()
    mode_norm = "complete"  # Single unified tier (faster tiers can later adjust Sobol/pass counts)

    def _is_canceled() -> bool:
        return bool(cancel_check is not None and cancel_check())

    if progress_cb is not None:
        progress_cb(0, 100, "Analyzing image noise, polarity, and sphere scale…", 0.0, -1.0)

    # 1. Build unified reference quality field & diagnostics on unblurred source channel
    ref_gray = _extract_channel(roi_rgb, base_params.color_channel)
    ref_field = ReferenceQualityField(ref_gray)
    diag = diagnose_image(roi_rgb, base_params, ref_field, keep_radius_bounds=keep_radius_bounds)
    clean_base = make_clean_base_params(base_params, diag)

    if scope in {"hough", "edcircles", "watershed"}:
        engines = [scope]
    else:
        engines = ["hough", "edcircles", "watershed"]
    if "edcircles" in engines and not edcircles_available():
        engines = [e for e in engines if e != "edcircles"]
        if not engines:
            engines = ["hough"]

    if _is_canceled():
        return AutoTuneResult(
            mode=mode_norm,
            scope=scope,
            diagnostics=diag,
            winner=None,
            engine_podium=[],
            total_tested=0,
            elapsed_s=time.perf_counter() - t_start,
            canceled=True,
        )

    # Multi-resolution Stage 1 screening ONLY on very large micrographs (> 3.0 MP & median_r >= 18 px)
    h_roi, w_roi = roi_rgb.shape[:2]
    max_allowed_r = max(12, min(h_roi, w_roi) // 5)
    use_downscale = (h_roi * w_roi) > 3_000_000 and diag.est_median_r >= 18.0
    if use_downscale:
        s_p1 = max(0.65, min(0.85, math.sqrt(1_600_000.0 / float(h_roi * w_roi))))
        roi_p1 = cv.resize(
            roi_rgb,
            (max(64, int(round(w_roi * s_p1))), max(64, int(round(h_roi * s_p1)))),
            interpolation=cv.INTER_AREA,
        )
        ref_field_p1 = ReferenceQualityField(_extract_channel(roi_p1, base_params.color_channel))
        cache_p1 = _BoundedPreprocCache(roi_p1, maxsize=24)
    else:
        s_p1 = 1.0
        ref_field_p1 = ref_field
        cache_p1 = None

    cache_full = _BoundedPreprocCache(roi_rgb, maxsize=24)

    # Build stratified Sobol ensembles for all engines in scope (8 Sobol + 2-3 anchors = 10-11/engine)
    sobol_by_engine: dict[str, list[DetectionParams]] = {
        eng: build_sobol_candidates(eng, clean_base, diag, n_sobol_pow2=3, seed=42)
        for eng in engines
    }
    sobol_counts = {eng: len(lst) for eng, lst in sobol_by_engine.items()}

    total_steps, work_total = _estimate_stage_budgets(
        engines, sobol_counts, use_downscale, keep_radius_bounds, diag, clean_base
    )
    tracker = _ProgressTracker(total_steps, work_total, t_start, progress_cb)
    tracker.start_work_clock()

    n_workers = min(4, max(1, os.cpu_count() or 2))
    total_tested = 0
    canceled = False
    best_by_engine: dict[str, AutoTuneCandidate] = {}
    seen_sigs: set[tuple[Any, ...]] = set()

    with ThreadPoolExecutor(max_workers=n_workers) as pool:
        # ------------------------------------------------------------------
        # STAGE 1: Stratified Sobol Global Exploration (all engines fairly)
        # ------------------------------------------------------------------
        stage1_jobs: list[DetectionParams] = []
        for eng in engines:
            stage1_jobs.extend(sobol_by_engine[eng])

        def _exec_s1(p_full: DetectionParams) -> AutoTuneCandidate:
            if use_downscale and cache_p1 is not None:
                p_s = scale_params(p_full, s_p1)
                g_s = cache_p1.get(p_s)
                c = _evaluate_candidate(g_s, p_s, ref_field_p1, keep_raw_dets=False)
                c.params = clone_params(p_full)
                return c
            g_f = cache_full.get(p_full)
            return _evaluate_candidate(g_f, p_full, ref_field, keep_raw_dets=True)

        s1_results_by_eng: dict[str, list[AutoTuneCandidate]] = {e: [] for e in engines}
        futs_s1 = [(pool.submit(_exec_s1, p), p.detector, format_preproc_label(p)) for p in stage1_jobs]
        for fut, det_name, plab in futs_s1:
            if _is_canceled():
                canceled = True
                for f_r, _, _ in futs_s1:
                    f_r.cancel()
                break
            cand = fut.result()
            total_tested += 1
            w_s1 = (0.45 * _ENGINE_WORK_WEIGHT.get(det_name, 1.0) + 0.10) if use_downscale else (_ENGINE_WORK_WEIGHT.get(det_name, 1.0) + 0.18)
            tracker.step(f"Global exploration: {det_name} ({plab})…", w_s1)
            s1_results_by_eng[det_name].append(cand)
            if not use_downscale:
                seen_sigs.add(_param_signature(cand.params))

        # Promote top-4 per engine to 100% full resolution when downscaling was used
        if not canceled and use_downscale:
            prom_jobs: list[DetectionParams] = []
            for eng in engines:
                lst = sorted(s1_results_by_eng[eng], key=lambda c: c.objective, reverse=True)
                picked = lst[:4]
                miss = 4 - len(picked)
                if miss > 0:
                    tracker.release_unused(miss, miss * (_ENGINE_WORK_WEIGHT.get(eng, 1.0) + 0.18))
                for item in picked:
                    prom_jobs.append(item.params)

            futs_p = [
                (
                    pool.submit(
                        lambda p: _evaluate_candidate(cache_full.get(p), p, ref_field, keep_raw_dets=True),
                        pp,
                    ),
                    pp.detector,
                    format_preproc_label(pp),
                )
                for pp in prom_jobs
            ]
            s1_results_by_eng = {e: [] for e in engines}
            for fut, det_name, plab in futs_p:
                if _is_canceled():
                    canceled = True
                    for f_r, _, _ in futs_p:
                        f_r.cancel()
                    break
                cand = fut.result()
                total_tested += 1
                seen_sigs.add(_param_signature(cand.params))
                tracker.step(f"Full-res verification: {det_name} ({plab})…", _ENGINE_WORK_WEIGHT.get(det_name, 1.0) + 0.18)
                s1_results_by_eng[det_name].append(cand)

        # Pick best full-resolution seed per engine and free raw_dets on losers
        for eng in engines:
            lst = sorted(s1_results_by_eng[eng], key=lambda c: c.objective, reverse=True)
            if lst:
                best_by_engine[eng] = lst[0]
                for loser in lst[1:]:
                    loser.raw_dets = None

        # ------------------------------------------------------------------
        # STAGE 2: Competitive Multi-Pass Joint Refinement (Full Resolution)
        # ------------------------------------------------------------------
        if not canceled and best_by_engine:
            ranked_engs = sorted(
                best_by_engine.keys(),
                key=lambda e: best_by_engine[e].objective,
                reverse=True,
            )
            leader_obj = best_by_engine[ranked_engs[0]].objective

            # Refine the Stage-1 Sobol leader plus any runner-up within >= 65% of the leader
            # (every engine already received full coupled Sobol exploration in Stage 1!).
            engines_to_refine: list[str] = []
            for rank_i, eng in enumerate(ranked_engs):
                if rank_i == 0 or leader_obj <= 0.0 or best_by_engine[eng].objective >= 0.65 * leader_obj:
                    engines_to_refine.append(eng)

            post_axes = build_post_filter_axes()
            n_post = sum(len(vs) for _, _, vs in post_axes)
            w_post = n_post * 0.05
            n_rad_budget = 0 if keep_radius_bounds else 5

            # Release budget for any non-competitive engine skipped in Stage 2
            for eng in engines:
                if eng not in engines_to_refine:
                    w_e = _ENGINE_WORK_WEIGHT.get(eng, 1.0)
                    n_2d = 10 if eng == "edcircles" else 9
                    ea = build_engine_refinement_axes(eng, clean_base, diag)
                    pa = build_preproc_refinement_axes(clone_params(clean_base, detector=eng), diag)
                    s_sk = n_2d + n_rad_budget + sum(len(v) for _, _, v in ea) + sum(len(v) for _, v in pa) + n_post
                    w_sk = (
                        (n_2d + n_rad_budget) * w_e
                        + sum(len(v) * (0.05 if po else w_e) for _, po, v in ea)
                        + sum(len(v) for _, v in pa) * (w_e + 0.18)
                        + w_post
                    )
                    tracker.release_unused(s_sk, w_sk)

            preproc_changed_by_eng: dict[str, bool] = {}
            for eng in engines_to_refine:
                if _is_canceled():
                    canceled = True
                    break
                cur = best_by_engine[eng]
                w_e = _ENGINE_WORK_WEIGHT.get(eng, 1.0)

                # 2a. Coupled 2D grid around primary correlated pair
                v_2d = build_coupled_2d_variants(eng, cur.params, diag)
                cur, n_ev, canceled = _run_axis_variants(
                    cur, v_2d, "2D coupled", "Refining", cache_full, ref_field,
                    pool, tracker, seen_sigs, cancel_check,
                )
                total_tested += n_ev
                if canceled:
                    best_by_engine[eng] = cur
                    break

                # 2b. Bidirectional radius-bounds optimization (widen AND tighten!)
                if not keep_radius_bounds:
                    det_radii = [float(d["radius_px"]) for d in (cur.raw_dets or [])]
                    v_rad = build_radius_bounds_variants(cur.params, det_radii, max_allowed_r)
                    unused_r = max(0, n_rad_budget - len(v_rad))
                    if unused_r > 0:
                        tracker.release_unused(unused_r, unused_r * w_e)
                    cur, n_ev, canceled = _run_axis_variants(
                        cur, v_rad, "radius bounds", "Refining", cache_full, ref_field,
                        pool, tracker, seen_sigs, cancel_check,
                    )
                    total_tested += n_ev
                    if canceled:
                        best_by_engine[eng] = cur
                        break

                # 2c. Full joint pass: engine thresholds -> preprocessing -> instant post-filter
                preproc_before = preproc_cache_key(cur.params)
                eng_axes = build_engine_refinement_axes(eng, cur.params, diag)
                for axis_name, post_only, variants in eng_axes:
                    if axis_name == "Sauvola window" and cur.params.ws_threshold_method != "sauvola":
                        tracker.release_unused(len(variants), len(variants) * w_e)
                        continue
                    cur, n_ev, canceled = _run_axis_variants(
                        cur, variants, axis_name, "Refining", cache_full, ref_field,
                        pool, tracker, seen_sigs, cancel_check, post_only=post_only,
                    )
                    total_tested += n_ev
                    if canceled:
                        break
                if canceled:
                    best_by_engine[eng] = cur
                    break

                pp_axes = build_preproc_refinement_axes(cur.params, diag)
                for axis_name, variants in pp_axes:
                    cur, n_ev, canceled = _run_axis_variants(
                        cur, variants, axis_name, "Preprocessing", cache_full, ref_field,
                        pool, tracker, seen_sigs, cancel_check, needs_preproc=True,
                    )
                    total_tested += n_ev
                    if canceled:
                        break
                if canceled:
                    best_by_engine[eng] = cur
                    break

                for axis_name, post_only, variants in post_axes:
                    cur, n_ev, canceled = _run_axis_variants(
                        cur, variants, axis_name, "Post-filter", cache_full, ref_field,
                        pool, tracker, seen_sigs, cancel_check, post_only=post_only,
                    )
                    total_tested += n_ev
                    if canceled:
                        break

                preproc_changed_by_eng[eng] = preproc_cache_key(cur.params) != preproc_before
                best_by_engine[eng] = cur

        # ------------------------------------------------------------------
        # STAGE 3: Winner Convergence Pass + Continuous Local Polish
        # ------------------------------------------------------------------
        if not canceled and best_by_engine:
            win_eng = max(best_by_engine.keys(), key=lambda e: best_by_engine[e].objective)
            cur = best_by_engine[win_eng]
            w_win = _ENGINE_WORK_WEIGHT.get(win_eng, 1.0)

            # 3a. Re-adapt winning engine thresholds if Stage 2 changed its preprocessing
            if preproc_changed_by_eng.get(win_eng, False):
                for axis_name, post_only, variants in build_engine_refinement_axes(win_eng, cur.params, diag):
                    if axis_name == "Sauvola window" and cur.params.ws_threshold_method != "sauvola":
                        tracker.release_unused(len(variants), len(variants) * w_win)
                        continue
                    cur, n_ev, canceled = _run_axis_variants(
                        cur, variants, axis_name, "Refining", cache_full, ref_field,
                        pool, tracker, seen_sigs, cancel_check, post_only=post_only,
                    )
                    total_tested += n_ev
                    if canceled:
                        break

            # 3b. Final bidirectional radius check after preprocessing & threshold refinement
            if not canceled and not keep_radius_bounds:
                det_radii = [float(d["radius_px"]) for d in (cur.raw_dets or [])]
                v_rad = build_radius_bounds_variants(cur.params, det_radii, max_allowed_r)
                cur, n_ev, canceled = _run_axis_variants(
                    cur, v_rad, "radius fine", "Local polish", cache_full, ref_field,
                    pool, tracker, seen_sigs, cancel_check,
                )
                total_tested += n_ev

            if not canceled:
                for axis_name, post_only, variants in build_local_polish_axes(cur.params):
                    cur, n_ev, canceled = _run_axis_variants(
                        cur, variants, axis_name, "Local polish", cache_full, ref_field,
                        pool, tracker, seen_sigs, cancel_check, post_only=post_only,
                    )
                    total_tested += n_ev
                    if canceled:
                        break

            if not canceled and abs(float(cur.params.gamma) - 1.0) > 1e-2:
                gam = float(cur.params.gamma)
                cur, n_ev, canceled = _run_axis_variants(
                    cur,
                    [
                        {"gamma": round(max(0.45, gam - 0.10), 2)},
                        {"gamma": round(min(2.00, gam + 0.10), 2)},
                    ],
                    "gamma fine",
                    "Local polish",
                    cache_full,
                    ref_field,
                    pool,
                    tracker,
                    seen_sigs,
                    cancel_check,
                    needs_preproc=True,
                )
                total_tested += n_ev

            best_by_engine[win_eng] = cur

    # Build final podium strictly sorted by unified Quality Q (== objective) and free raw_dets
    podium = sorted(best_by_engine.values(), key=lambda c: c.objective, reverse=True)
    for c in podium:
        c.raw_dets = None
    winner = podium[0] if (podium and podium[0].count > 0) else None

    elapsed_s = time.perf_counter() - t_start
    tracker.emit("Auto-Tune complete.", finish=True)
    return AutoTuneResult(
        mode=mode_norm,
        scope=scope,
        diagnostics=diag,
        winner=winner,
        engine_podium=podium,
        total_tested=total_tested,
        elapsed_s=elapsed_s,
        canceled=canceled,
    )
