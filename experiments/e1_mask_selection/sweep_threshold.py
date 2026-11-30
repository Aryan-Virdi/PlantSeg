"""Sweep a FIXED index threshold and show the trade-off: box coverage (G1-style) vs how much of the photo is called canopy.

Use on the dev split (train). The clamped Otsu default hit its ceiling on most photos, so the ceiling was
effectively choosing the threshold; this makes that choice explicit. 'otsu-free' = per-photo Otsu with no clamp.
"""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np

from candidates import DEFAULT_MORPH, INDEX_FUNCS, clean_mask, threshold_index
from common import (DEFAULT_COCO, DEFAULT_IMAGES, DEFAULT_MANIFEST, load_photos, new_run_dir,
                    read_rgb, resize_long_side, RUNS_DIR)
from run_probe import box_coverage


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--index", choices=list(INDEX_FUNCS), default="exg")
    ap.add_argument("--thresholds", type=float, nargs="+", default=[0.03, 0.06, 0.09, 0.12, 0.15, 0.20, 0.25, 0.30])
    ap.add_argument("--splits", nargs="*", default=["train"])
    ap.add_argument("--work-long-side", type=int, default=1024, help="smaller than the probe, for speed")
    ap.add_argument("--close-frac", type=float, default=DEFAULT_MORPH["close_frac"])
    ap.add_argument("--hole-frac", type=float, default=DEFAULT_MORPH["hole_frac"])
    ap.add_argument("--min-comp-frac", type=float, default=DEFAULT_MORPH["min_comp_frac"])
    ap.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    ap.add_argument("--coco", type=Path, default=DEFAULT_COCO)
    ap.add_argument("--images", type=Path, default=DEFAULT_IMAGES)
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    morph = {"close_frac": a.close_frac, "hole_frac": a.hole_frac, "min_comp_frac": a.min_comp_frac}

    photos = [p for p in load_photos(a.coco, a.images, a.manifest) if p.image_path and p.split in a.splits]
    if a.limit:
        photos = photos[: a.limit]
    settings = [("otsu-free", None)] + [(f"{t:.3f}", t) for t in a.thresholds]
    cov = {k: [] for k, _ in settings}
    frac = {k: [] for k, _ in settings}

    for i, p in enumerate(photos, 1):
        rgb, scale = resize_long_side(read_rgb(p.image_path), a.work_long_side)
        idx = INDEX_FUNCS[a.index](rgb)
        for k, t in settings:
            if t is None:
                raw, _ = threshold_index(idx, a.index, "otsu", floor=-9.0, ceil=9.0)
            else:
                raw = idx > t
            m = clean_mask(raw, **morph)
            frac[k].append(float(m.mean()))
            for box in p.boxes:
                cov[k].append(box_coverage(m, box, scale)[0])
        if i % 20 == 0 or i == len(photos):
            print(f"  {i}/{len(photos)} photos")

    out = new_run_dir(RUNS_DIR)
    rows = []
    print(f"\nindex={a.index} splits={a.splits} photos={len(photos)} boxes={len(cov[settings[0][0]])}")
    print(f"{'thr':>10} {'cov>=0.40':>10} {'cov>=0.10':>10} {'median cov':>11} {'canopy p10':>11} {'canopy med':>11} {'canopy p90':>11}")
    for k, _ in settings:
        c, f = np.array(cov[k]), np.array(frac[k])
        r = {"thr": k, "share_ge_040": round(float((c >= 0.4).mean()), 3), "share_ge_010": round(float((c >= 0.1).mean()), 3),
             "median_cov": round(float(np.median(c)), 3), "canopy_p10": round(float(np.percentile(f, 10)), 3),
             "canopy_median": round(float(np.median(f)), 3), "canopy_p90": round(float(np.percentile(f, 90)), 3)}
        rows.append(r)
        print(f"{k:>10} {r['share_ge_040']:>10} {r['share_ge_010']:>10} {r['median_cov']:>11} "
              f"{r['canopy_p10']:>11} {r['canopy_median']:>11} {r['canopy_p90']:>11}")
    with open(out / "sweep.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"\nWrote {out / 'sweep.csv'}")


if __name__ == "__main__":
    main()