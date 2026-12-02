"""Synthetic yellowing positive control (detection limits).

On healthy photos, rotate the a*-b* hue of a soft round patch toward yellow by `shift` degrees (chroma and
lightness preserved), then run the channel and ask whether it flags the patch. shift=0 is the chance baseline.
The ROI is computed once from the unmodified photo. This is NOT real yellowing: it measures how small and how weak a
hue shift each smoothing scale can detect, and must be read together with the false-alarm table from e3_calibrate.
"""
from __future__ import annotations

import argparse
import csv
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np

import e3_color_channel.color_channel as cc
from e3_color_channel.color_channel import Params, compute_scores, extract, to_working
from e1_mask_selection.common import (DEFAULT_COCO, DEFAULT_IMAGES, DEFAULT_MANIFEST, device_proxy, load_photos, new_run_dir,
                    read_rgb)
from e3_color_channel.e3_calibrate import edge_exclude

HERE = Path(__file__).resolve().parent


def apply_patch(rgb, cx, cy, diam, shift_deg):
    if shift_deg == 0:
        return rgb
    h, w = rgb.shape[:2]
    r = diam / 2.0
    x0, x1 = max(0, int(cx - 1.5 * r)), min(w, int(cx + 1.5 * r) + 1)
    y0, y1 = max(0, int(cy - 1.5 * r)), min(h, int(cy + 1.5 * r) + 1)
    crop = rgb[y0:y1, x0:x1]
    lab = cv2.cvtColor(crop, cv2.COLOR_RGB2LAB).astype(np.float32)
    a, b = lab[..., 1] - 128, lab[..., 2] - 128
    ang, c = np.arctan2(b, a), np.hypot(a, b)
    yy, xx = np.mgrid[y0:y1, x0:x1]
    d = np.hypot(xx - cx, yy - cy)
    wgt = np.clip(1.0 - (d - 0.7 * r) / (0.3 * r), 0.0, 1.0)      # full strength to 0.7r, fading to 0 at r
    ang2 = ang - np.radians(shift_deg) * wgt
    lab[..., 1] = np.clip(c * np.cos(ang2) + 128, 0, 255)
    lab[..., 2] = np.clip(c * np.sin(ang2) + 128, 0, 255)
    out = rgb.copy()
    out[y0:y1, x0:x1] = cv2.cvtColor(lab.astype(np.uint8), cv2.COLOR_LAB2RGB)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    ap.add_argument("--coco", type=Path, default=DEFAULT_COCO)
    ap.add_argument("--images", type=Path, default=DEFAULT_IMAGES)
    ap.add_argument("--n-photos", type=int, default=20)
    ap.add_argument("--placements", type=int, default=2)
    ap.add_argument("--sigmas", type=float, nargs="+", default=[3, 6, 12, 24])
    ap.add_argument("--zs", type=float, nargs="+", default=[2.5, 3.0])
    ap.add_argument("--diams", type=int, nargs="+", default=[12, 24, 48, 96], help="patch diameter, working px")
    ap.add_argument("--shifts", type=float, nargs="+", default=[5, 10, 15, 25], help="hue shift toward yellow, degrees")
    ap.add_argument("--min-dev", type=float, default=3.0)
    ap.add_argument("--short-side", type=int, default=1000)
    ap.add_argument("--min-area-frac", type=float, default=0.0005,
                    help="smallest region kept, as a fraction of the working image (0.0005 = ~660 px at 1000x1330)")
    ap.add_argument("--edge-frac", type=float, default=0.12)
    ap.add_argument("--hit-overlap", type=float, default=0.25, help="fraction of the patch that must be flagged")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--quick", action="store_true", help="small grid for a fast check")
    a = ap.parse_args()
    if a.quick:
        a.n_photos, a.sigmas, a.diams, a.shifts, a.zs = 6, [6, 12], [24, 48], [10, 25], [3.0]

    rng = np.random.default_rng(a.seed)
    pool = [p for p in load_photos(a.coco, a.images, a.manifest) if p.image_path and not p.boxes]
    idx = rng.permutation(len(pool))[: a.n_photos]
    photos = [pool[i] for i in idx]
    run = new_run_dir(HERE / "runs")
    shifts = [0.0] + [float(s) for s in a.shifts]
    rows = []
    for i, p in enumerate(photos, 1):
        rgb, scale = to_working(read_rgb(p.image_path), a.short_side)
        h, w = rgb.shape[:2]
        excl = edge_exclude((h, w), a.edge_frac)
        base_p = Params(min_area_frac=a.min_area_frac, short_side=a.short_side, min_dev_deg=a.min_dev)
        sc0 = compute_scores(rgb, scale, base_p, excl)
        if sc0.skipped:
            continue
        roi = sc0.roi
        k = max(a.diams) | 1
        placeable = cv2.erode((roi & ~excl).astype(np.uint8), np.ones((k, k), np.uint8)).astype(bool)
        ys, xs = np.nonzero(placeable)
        if len(xs) == 0:
            continue
        dev = device_proxy(p.stem, p.width, p.height)
        for pl in range(a.placements):
            j = int(rng.integers(len(xs)))
            cx, cy = int(xs[j]), int(ys[j])
            yy, xx = np.ogrid[:h, :w]
            for diam in a.diams:
                disk = ((xx - cx) ** 2 + (yy - cy) ** 2) <= (diam / 2.0) ** 2
                for shift in shifts:
                    mod = apply_patch(rgb, cx, cy, diam, shift)
                    for sigma in a.sigmas:
                        prm = Params(min_area_frac=a.min_area_frac, short_side=a.short_side, sigma=sigma, min_dev_deg=a.min_dev)
                        sc = compute_scores(mod, scale, prm, excl, roi=roi)
                        if sc.skipped:
                            continue
                        for z in a.zs:
                            masks, regs = extract(sc, prm, z_thresh=z, kinds=("yellowing",))
                            ov = float((masks["yellowing"][disk] > 0).mean())
                            outside = sum(1 for r in regs if np.hypot(r["centroid_work"][0] - cx,
                                                                      r["centroid_work"][1] - cy) > diam / 2.0)
                            rows.append({"photo": p.stem, "device": dev, "placement": pl, "sigma": sigma, "z": z,
                                         "diam": diam, "shift": shift, "overlap": round(ov, 3),
                                         "hit": int(ov >= a.hit_overlap), "n_regions_outside": outside})
        print(f"  {i}/{len(photos)} photos")

    with open(run / "synthetic.csv", "w", newline="", encoding="utf-8") as f:
        w_ = csv.DictWriter(f, fieldnames=list(rows[0]))
        w_.writeheader()
        w_.writerows(rows)

    agg = defaultdict(list)
    for r in rows:
        agg[(r["z"], r["sigma"], r["diam"], r["shift"])].append(r["hit"])
    print(f"\nDetection rate (%) of the synthetic patch; {len(photos)} photos x {a.placements} placements; "
          f"hit = >= {a.hit_overlap:.0%} of the patch flagged. Column 0 is the chance baseline.")
    for z in a.zs:
        print(f"\n z = {z}")
        print(f"{'sigma':>6} {'diam':>5} " + " ".join(f"{'+' + str(int(s)) if s else '0':>6}" for s in shifts) + "   min shift for >=80% (chance <=10%)")
        for sigma in a.sigmas:
            for diam in a.diams:
                rates = [100 * np.mean(agg[(z, sigma, diam, s)]) if agg.get((z, sigma, diam, s)) else float("nan")
                         for s in shifts]
                chance = rates[0]
                need = next((s for s, r_ in zip(shifts[1:], rates[1:]) if r_ >= 80 and chance <= 10), None)
                print(f"{sigma:>6g} {diam:>5} " + " ".join(f"{r_:6.0f}" for r_ in rates) +
                      f"   {('+' + str(int(need)) + ' deg') if need is not None else 'not reached'}")
    print(f"\nWrote {run / 'synthetic.csv'}")


if __name__ == "__main__":
    main()