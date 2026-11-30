"""Canopy-mask candidates for E1: ExG (chromatic excess green), VARI, and precomputed masks (e.g. teacher union).

Index thresholds are STARTING POINTS. Tune them on train-split photos only and report on valid/test.
"""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

# index -> (display range used to scale to uint8 for Otsu, default floor, default ceiling)
INDEX_CFG = {
    "exg":  {"range": (-0.4, 0.6), "floor": 0.03, "ceil": 0.12},
    "vari": {"range": (-0.5, 0.8), "floor": 0.03, "ceil": 0.15},
}
DEFAULT_MORPH = {"close_frac": 0.004, "hole_frac": 0.0005, "min_comp_frac": 0.0002}


def exg_index(rgb: np.ndarray) -> np.ndarray:
    """Excess green on chromatic coordinates: 2g - r - b with r+g+b = 1 (reduces brightness dependence)."""
    f = rgb.astype(np.float32)
    s = f.sum(axis=2) + 1e-6
    r, g, b = f[..., 0] / s, f[..., 1] / s, f[..., 2] / s
    return 2 * g - r - b


def vari_index(rgb: np.ndarray) -> np.ndarray:
    """VARI = (G - R) / (G + R - B). Denominator is clamped; VARI is unstable when it is near zero."""
    f = rgb.astype(np.float32) / 255.0
    r, g, b = f[..., 0], f[..., 1], f[..., 2]
    den = np.maximum(g + r - b, 0.02)
    return np.clip((g - r) / den, -1.0, 1.0)


INDEX_FUNCS = {"exg": exg_index, "vari": vari_index}


def threshold_index(idx: np.ndarray, name: str, mode: str = "otsu", floor=None, ceil=None):
    cfg = INDEX_CFG[name]
    lo, hi = cfg["range"]
    floor = cfg["floor"] if floor is None else floor
    ceil = cfg["ceil"] if ceil is None else ceil
    if mode == "fixed":
        thr = floor
    else:
        u8 = np.clip((idx - lo) / (hi - lo) * 255.0, 0, 255).astype(np.uint8)
        t, _ = cv2.threshold(u8, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        thr = lo + (t / 255.0) * (hi - lo)
        thr = min(max(thr, floor), ceil)   # floor/ceil stop Otsu splitting an all-canopy photo in half
    return idx > thr, float(thr)


def clean_mask(m: np.ndarray, close_frac: float, hole_frac: float, min_comp_frac: float) -> np.ndarray:
    """Close gaps, fill small interior holes (shadow gaps, lesions), drop tiny specks."""
    h, w = m.shape
    m = m.astype(np.uint8)
    k = max(3, int(round(close_frac * max(h, w))))
    k += (k + 1) % 2                       # force odd
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))

    # fill small background components that do not touch the image border
    n, lab, st, _ = cv2.connectedComponentsWithStats((1 - m).astype(np.uint8), connectivity=4)
    if n > 1:
        x, y, bw, bh, area = st[:, 0], st[:, 1], st[:, 2], st[:, 3], st[:, 4]
        touches = (x == 0) | (y == 0) | (x + bw >= w) | (y + bh >= h)
        small = (area <= hole_frac * h * w) & ~touches
        small[0] = False
        m[small[lab]] = 1

    # drop tiny foreground specks
    n, lab, st, _ = cv2.connectedComponentsWithStats(m, connectivity=8)
    if n > 1:
        keep = st[:, 4] >= min_comp_frac * h * w
        keep[0] = False
        m = keep[lab].astype(np.uint8)
    return m.astype(bool)


def index_mask(rgb: np.ndarray, name: str, mode="otsu", floor=None, ceil=None, morph=None, shadow_frac=None):
    """Vegetation-index mask. If shadow_frac is set, also drop pixels darker than shadow_frac * median L* of the
    vegetation pixels (same idea as the discoloration prototype's shadow exclusion), before morphology."""
    morph = {**DEFAULT_MORPH, **(morph or {})}
    raw, thr = threshold_index(INDEX_FUNCS[name](rgb), name, mode, floor, ceil)
    if shadow_frac is not None and raw.any():
        L = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB)[..., 0].astype(np.float32)
        raw = raw & (L >= shadow_frac * float(np.median(L[raw])))
    return clean_mask(raw, **morph), thr


def load_precomputed(directory: Path, stem: str, shape_hw):
    """Photo-level mask PNG named <stem>.png (>0 = canopy). Returns None if missing."""
    p = Path(directory) / f"{stem}.png"
    if not p.exists():
        return None
    m = cv2.imread(str(p), cv2.IMREAD_GRAYSCALE)
    if m is None:
        return None
    if m.shape != tuple(shape_hw):
        m = cv2.resize(m, (shape_hw[1], shape_hw[0]), interpolation=cv2.INTER_NEAREST)
    return m > 0