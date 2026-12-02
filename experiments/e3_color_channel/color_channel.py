"""E3 color channel: hue-deviation scoring inside the E1 region of interest (ROI).

Adapted from the canopy_discoloration.py prototype (hue angle in the a*-b* plane, normalized convolution,
robust z-score against the photo's own median hue). Differences from the prototype:
  * ROI comes from E1 (ExG threshold + shadow exclusion), not a bare ExG mask
  * working size is set by the image SHORT side (devices differ in resolution and aspect ratio)
  * detector boxes (or any mask) can be excluded from baseline, smoothing and detection ("pixel subtraction")
  * photos with almost no canopy are skipped ("roi_too_small")
  * regions are split by mean hue into 'yellowing' and 'browning' (browning is the detector's job)
  * the pale/bleached branch is NOT ported
"""
from __future__ import annotations

import sys
from dataclasses import asdict, dataclass
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
E1_DIR = HERE.parent / "e1_mask_selection"
if str(E1_DIR) not in sys.path:
    sys.path.insert(0, str(E1_DIR))
from e1_mask_selection.candidates import exg_index, index_mask  # noqa: E402


@dataclass
class Params:
    short_side: int = 1000          # working size of the SHORT image side (never upscaled)
    exg_thr: float = 0.06           # E1 ROI: ExG threshold
    roi_shadow_frac: float = 0.45   # E1 ROI: drop pixels darker than this fraction of median vegetation L*
    min_roi_frac: float = 0.03      # below this ROI fraction the photo is treated as 'no canopy'
    glare_l: int = 235
    glare_chroma: float = 15.0
    min_chroma: float = 12.0
    ang_lo: float = 30.0
    ang_hi: float = 175.0
    sigma: float = 6.0              # smoothing scale in working pixels
    min_support: float = 0.3
    spread_floor: float = 0.5       # degrees; stops z-scores exploding on very uniform photos
    z_thresh: float = 2.5
    min_dev_deg: float = 3.0
    min_area_frac: float = 0.0005   # of the working image
    brown_angle: float = 75.0       # region mean hue below this = 'browning', else 'yellowing' (unvalidated)
    abs_angle: float | None = None  # None = relative mode; else flag smoothed hue below this angle (degrees)


@dataclass
class Scores:
    rgb: np.ndarray
    scale: float
    roi: np.ndarray
    valid: np.ndarray
    shadow: np.ndarray
    hue_s: np.ndarray
    support: np.ndarray
    score: np.ndarray
    dev: np.ndarray
    baseline: float
    spread: float
    L_med: float
    chroma_med: float
    skipped: str | None = None


def to_working(rgb: np.ndarray, short_side: int):
    h, w = rgb.shape[:2]
    scale = short_side / min(h, w)
    if scale >= 1.0:
        return rgb, 1.0
    return cv2.resize(rgb, (round(w * scale), round(h * scale)), interpolation=cv2.INTER_AREA), scale


def boxes_mask(boxes, shape_hw, scale, margin_frac=0.0, margin_px=0.0) -> np.ndarray:
    """Boolean mask of (x1, y1, x2, y2) boxes given in full-resolution pixels, expanded by a margin."""
    h, w = shape_hw
    m = np.zeros((h, w), bool)
    for x1, y1, x2, y2 in boxes:
        mx = margin_frac * (x2 - x1) * scale + margin_px
        my = margin_frac * (y2 - y1) * scale + margin_px
        xa, ya = int(max(0, np.floor(x1 * scale - mx))), int(max(0, np.floor(y1 * scale - my)))
        xb, yb = int(min(w, np.ceil(x2 * scale + mx))), int(min(h, np.ceil(y2 * scale + my)))
        if xb > xa and yb > ya:
            m[ya:yb, xa:xb] = True
    return m


def normalized_blur(values: np.ndarray, weights: np.ndarray, sigma: float):
    """Gaussian smoothing where only weighted (valid) pixels contribute."""
    w = weights.astype(np.float32)
    num = cv2.GaussianBlur(values * w, (0, 0), sigma)
    den = cv2.GaussianBlur(w, (0, 0), sigma)
    return num / np.maximum(den, 1e-6), den


def compute_scores(rgb: np.ndarray, scale: float, p: Params, exclude=None, roi=None) -> Scores:
    """rgb: uint8 RGB at working resolution. exclude: bool mask removed from baseline, smoothing and detection.
    roi: optionally reuse a precomputed ROI (e.g. from the unmodified image in the synthetic test)."""
    h, w = rgb.shape[:2]
    lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB)
    L = lab[..., 0].astype(np.float32)
    a = lab[..., 1].astype(np.float32) - 128.0
    b = lab[..., 2].astype(np.float32) - 128.0
    chroma = np.hypot(a, b)
    ang = np.degrees(np.arctan2(b, a))
    veg = exg_index(rgb) > p.exg_thr
    if roi is None:
        roi, _ = index_mask(rgb, "exg", "fixed", p.exg_thr, None, None, p.roi_shadow_frac)
    L_ref = float(np.median(L[veg])) if veg.any() else float(np.median(L))
    shadow = veg & (L < p.roi_shadow_frac * L_ref)
    zero = np.zeros((h, w), np.float32)

    def skip(reason):
        return Scores(rgb, scale, roi, np.zeros((h, w), bool), shadow, zero, zero, zero, zero,
                      float("nan"), float("nan"), float("nan"), float("nan"), reason)

    if roi.mean() < p.min_roi_frac:
        return skip("roi_too_small")
    glare = (L > p.glare_l) & (chroma < p.glare_chroma)
    band = (chroma >= p.min_chroma) & (ang >= p.ang_lo) & (ang <= p.ang_hi)
    valid = roi & ~glare & band
    if exclude is not None:
        valid &= ~exclude
    valid = cv2.morphologyEx(valid.astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8)).astype(bool)
    if valid.sum() < 100:
        return skip("too_few_valid")

    # smooth the (a*, b*) VECTOR, not the angle (angles wrap)
    a_s, support = normalized_blur(a, valid, p.sigma)
    b_s, _ = normalized_blur(b, valid, p.sigma)
    hue_s = np.degrees(np.arctan2(b_s, a_s)).astype(np.float32)
    ok = valid & (support > p.min_support)
    if ok.sum() < 50:
        return skip("low_support")
    sample = hue_s[ok]
    baseline = float(np.median(sample))
    spread = max(1.4826 * float(np.median(np.abs(sample - baseline))), p.spread_floor)

    if p.abs_angle is None:
        dev = baseline - hue_s                 # positive = shifted toward yellow/brown
        score = dev / spread
    else:
        dev = p.abs_angle - hue_s              # degrees below the fixed threshold
        score = dev.copy()
    score = score.astype(np.float32)
    dev = dev.astype(np.float32)
    low = support <= p.min_support
    score[low] = 0
    dev[low] = 0
    return Scores(rgb, scale, roi, valid, shadow, hue_s, support.astype(np.float32), score, dev,
                  baseline, spread, float(np.median(L[valid])), float(np.median(chroma[valid])), None)


def extract(sc: Scores, p: Params, z_thresh=None, min_dev=None, min_area_frac=None,
            kinds=("yellowing", "browning"), detect_exclude=None):
    """Threshold the score map -> ({'yellowing': mask, 'browning': mask}, regions)."""
    z_thresh = p.z_thresh if z_thresh is None else z_thresh
    min_dev = p.min_dev_deg if min_dev is None else min_dev
    min_area_frac = p.min_area_frac if min_area_frac is None else min_area_frac
    h, w = sc.score.shape
    masks = {"yellowing": np.zeros((h, w), np.uint8), "browning": np.zeros((h, w), np.uint8)}
    if sc.skipped:
        return masks, []

    allowed = sc.roi & (sc.support > p.min_support)
    if detect_exclude is not None:
        allowed &= ~detect_exclude
    hit = ((sc.score > z_thresh) & (sc.dev > min_dev)) if p.abs_angle is None else (sc.dev > 0)
    flagged = ((hit & allowed).astype(np.uint8)) * 255
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    flagged = cv2.morphologyEx(flagged, cv2.MORPH_OPEN, k)
    flagged = cv2.morphologyEx(flagged, cv2.MORPH_CLOSE, k)

    n, labels, stats, cents = cv2.connectedComponentsWithStats(flagged, connectivity=8)
    min_area = max(1, int(min_area_frac * h * w))
    roi_px = max(int(sc.roi.sum()), 1)
    keep = {"yellowing": np.zeros(n, bool), "browning": np.zeros(n, bool)}
    regions = []
    for i in range(1, n):
        x, y, bw, bh, area = [int(v) for v in stats[i]]
        if area < min_area:
            continue
        sl = (slice(y, y + bh), slice(x, x + bw))
        sub = labels[sl] == i
        mean_hue = float(sc.hue_s[sl][sub].mean())
        kind = "yellowing" if mean_hue >= p.brown_angle else "browning"
        if kind not in kinds:
            continue
        keep[kind][i] = True
        s = sc.scale
        regions.append({
            "kind": kind,
            "area_px_work": area,
            "area_pct_roi": round(100.0 * area / roi_px, 4),
            "area_px": int(round(area / (s * s))),
            "bbox_work": [x, y, bw, bh],
            "bbox_xyxy": [int(round(x / s)), int(round(y / s)), int(round((x + bw) / s)), int(round((y + bh) / s))],
            "centroid_work": [round(float(cents[i][0]), 1), round(float(cents[i][1]), 1)],
            "mean_score": round(float(sc.score[sl][sub].mean()), 3),
            "peak_score": round(float(sc.score[sl][sub].max()), 3),
            "mean_hue_deg": round(mean_hue, 2),
        })
    for kind in masks:
        masks[kind] = keep[kind][labels].astype(np.uint8) * 255
    regions.sort(key=lambda r: r["area_px_work"], reverse=True)
    for j, r in enumerate(regions, 1):
        r["id"] = j
    return masks, regions


def to_records(photo: str, regions, p: Params, kinds=("yellowing",)):
    """Region records in the planned schema (no confidence: the deviation score is not a probability)."""
    return [{
        "photo": photo,
        "class_name": "color_yellowing" if r["kind"] == "yellowing" else "color_browning",
        "source": "color_stat",
        "bbox_xyxy": r["bbox_xyxy"],
        "area_px": r["area_px"],
        "area_pct_of_roi": r["area_pct_roi"],
        "deviation_score": r["mean_score"],
        "peak_score": r["peak_score"],
        "mean_hue_deg": r["mean_hue_deg"],
        "sigma": p.sigma, "z_thresh": p.z_thresh,
    } for r in regions if r["kind"] in kinds]


def render_overlay(sc: Scores, masks, regions, max_regions=25) -> np.ndarray:
    out = sc.rgb.copy()
    tint = out.copy()
    tint[sc.shadow] = (0, 120, 255)          # excluded deep shadow shown blue
    out = cv2.addWeighted(tint, 0.35, out, 0.65, 0)
    for kind, color in (("yellowing", (255, 0, 0)), ("browning", (255, 170, 0))):
        cnts, _ = cv2.findContours(masks[kind], cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(out, cnts, -1, color, 2)
    for r in regions[:max_regions]:
        cx, cy = map(int, r["centroid_work"])
        cv2.putText(out, str(r["id"]), (cx, cy), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 3, cv2.LINE_AA)
        cv2.putText(out, str(r["id"]), (cx, cy), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 0, 0), 1, cv2.LINE_AA)
    return out


def render_heat(sc: Scores) -> np.ndarray:
    if sc.skipped or not sc.valid.any():
        return np.zeros_like(sc.rgb)
    top = max(6.0, float(np.percentile(sc.score[sc.valid], 99)))
    s = np.clip(sc.score, 0, top) / top
    heat = cv2.applyColorMap((s * 255).astype(np.uint8), cv2.COLORMAP_INFERNO)
    heat = cv2.cvtColor(heat, cv2.COLOR_BGR2RGB)
    heat[~sc.roi] = (heat[~sc.roi] * 0.25).astype(np.uint8)
    return heat


def params_dict(p: Params) -> dict:
    return asdict(p)