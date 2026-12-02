"""False-alarm calibration on the zero-box (presumed healthy) photos.

For every zero-box photo, run the color channel over a grid of smoothing scales (sigma) and z thresholds with the
top/bottom edge bands excluded (you said necrosis can appear there). Reports, per device-proxy group:
  * how often a photo gets >=1 'yellowing' region (an UPPER bound on the false-alarm rate: some photos may hold
    subtle real discoloration),
  * baseline-hue / lightness statistics, which reveal device differences (and mixed groups) that matter for
    any absolute hue threshold.
Also writes a review sheet of the most-flagged photos so you can judge by eye whether the flags are real.
"""
from __future__ import annotations

import argparse
import csv
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np

import e3_color_channel.color_channel as cc
from e3_color_channel.color_channel import Params, compute_scores, extract, render_overlay, to_working
from e1_mask_selection.common import (DEFAULT_COCO, DEFAULT_IMAGES, DEFAULT_MANIFEST, device_proxy, load_photos, new_run_dir,
                    read_rgb, resize_long_side)

HERE = Path(__file__).resolve().parent


def edge_exclude(shape_hw, frac):
    h, w = shape_hw
    m = np.zeros((h, w), bool)
    k = int(round(frac * h))
    if k:
        m[:k] = True
        m[h - k:] = True
    return m


def q(v, pct):
    return float(np.percentile(v, pct)) if len(v) else float("nan")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    ap.add_argument("--coco", type=Path, default=DEFAULT_COCO)
    ap.add_argument("--images", type=Path, default=DEFAULT_IMAGES)
    ap.add_argument("--sigmas", type=float, nargs="+", default=[3, 6, 12, 24])
    ap.add_argument("--zs", type=float, nargs="+", default=[2.0, 2.5, 3.0, 4.0])
    ap.add_argument("--min-dev", type=float, default=3.0)
    ap.add_argument("--short-side", type=int, default=1000)
    ap.add_argument("--min-area-frac", type=float, default=0.0005,
                    help="smallest region kept, as a fraction of the working image (0.0005 = ~660 px at 1000x1330)")
    ap.add_argument("--edge-frac", type=float, default=0.12)
    ap.add_argument("--review-sigma", type=float, default=6.0)
    ap.add_argument("--review-z", type=float, default=3.0)
    ap.add_argument("--review-n", type=int, default=12)
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()

    photos = [p for p in load_photos(a.coco, a.images, a.manifest) if p.image_path and not p.boxes]
    if a.limit:
        photos = photos[: a.limit]
    if not photos:
        raise SystemExit("No zero-box photos found.")
    run = new_run_dir(HERE / "runs")
    print(f"{len(photos)} zero-box photos; run folder {run}")

    rows, stat_rows = [], []
    for i, p in enumerate(photos, 1):
        rgb, scale = to_working(read_rgb(p.image_path), a.short_side)
        excl = edge_exclude(rgb.shape[:2], a.edge_frac)
        dev = device_proxy(p.stem, p.width, p.height)
        for k, sigma in enumerate(a.sigmas):
            prm = Params(min_area_frac=a.min_area_frac, short_side=a.short_side, sigma=sigma, min_dev_deg=a.min_dev)
            sc = compute_scores(rgb, scale, prm, excl)
            base = {"photo": p.stem, "device": dev, "split": p.split, "sigma": sigma}
            if sc.skipped:
                rows.append({**base, "z": "", "skipped": sc.skipped})
                continue
            if k == 0:
                stat_rows.append({"photo": p.stem, "device": dev, "baseline_deg": sc.baseline, "spread_deg": sc.spread,
                                  "L_med": sc.L_med, "chroma_med": sc.chroma_med, "roi_frac": float(sc.roi.mean()),
                                  "shadow_frac": float(sc.shadow.mean())})
            for z in a.zs:
                _, regs = extract(sc, prm, z_thresh=z)
                ys = [r for r in regs if r["kind"] == "yellowing"]
                rows.append({**base, "z": z, "skipped": "", "n_yellow": len(ys),
                             "yellow_area_pct_roi": round(sum(r["area_pct_roi"] for r in ys), 4),
                             "n_brown": len(regs) - len(ys)})
        if i % 10 == 0 or i == len(photos):
            print(f"  {i}/{len(photos)}")

    def write(name, data):
        keys = []
        for r in data:
            for kk in r:
                if kk not in keys:
                    keys.append(kk)
        with open(run / name, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=keys)
            w.writeheader()
            w.writerows(data)

    write("calibration.csv", rows)
    write("device_stats.csv", stat_rows)

    # ---- device / baseline statistics
    print("\nPer device-proxy group (first sigma, healthy photos, edge bands excluded)")
    print(f"{'group':28} {'n':>3} {'hue p10':>8} {'hue p50':>8} {'hue p90':>8} {'spread med':>10} {'L med':>7} {'ROI med':>8}")
    by_dev = defaultdict(list)
    for r in stat_rows:
        by_dev[r["device"]].append(r)
    for d, rs in sorted(by_dev.items()):
        hue = [r["baseline_deg"] for r in rs]
        print(f"{d:28} {len(rs):>3} {q(hue, 10):8.1f} {q(hue, 50):8.1f} {q(hue, 90):8.1f} "
              f"{q([r['spread_deg'] for r in rs], 50):10.2f} {q([r['L_med'] for r in rs], 50):7.1f} "
              f"{q([r['roi_frac'] for r in rs], 50):8.2f}")
    print("(A wide hue p10-p90 range or a bimodal L within one group suggests two devices share that group.)")

    # ---- false-alarm summary
    agg = defaultdict(list)
    for r in rows:
        if r["skipped"] == "" and r.get("z", "") != "":
            agg[(r["device"], r["sigma"], r["z"])].append(r)
    summary = []
    for (d, sg, z), rs in sorted(agg.items()):
        ny = np.array([r["n_yellow"] for r in rs], float)
        ar = np.array([r["yellow_area_pct_roi"] for r in rs], float)
        summary.append({"device": d, "sigma": sg, "z": z, "n_photos": len(rs),
                        "share_photos_flagged": round(float((ny > 0).mean()), 3),
                        "median_regions": float(np.median(ny)), "p90_regions": q(ny, 90),
                        "median_area_pct_roi": round(float(np.median(ar)), 4), "p90_area_pct_roi": round(q(ar, 90), 4)})
    write("false_alarm_summary.csv", summary)
    print("\nFalse alarms per healthy photo (share of photos with >=1 yellowing region; p90 = 90th percentile)")
    print(f"{'group':28} {'sigma':>5} {'z':>4} {'n':>3} {'flagged':>8} {'med reg':>8} {'p90 reg':>8} {'p90 area%':>10}")
    for r in summary:
        print(f"{r['device']:28} {r['sigma']:>5} {r['z']:>4} {r['n_photos']:>3} {r['share_photos_flagged']:>8} "
              f"{r['median_regions']:>8} {r['p90_regions']:>8} {r['p90_area_pct_roi']:>10}")

    # ---- review sheet for the most-flagged photos at the review setting
    rev = [r for r in rows if r["skipped"] == "" and r.get("z", "") != ""
           and r["sigma"] == a.review_sigma and r["z"] == a.review_z]
    rev.sort(key=lambda r: r["yellow_area_pct_roi"], reverse=True)
    top = [r for r in rev if r["n_yellow"] > 0][: a.review_n]
    by_stem = {p.stem: p for p in photos}
    panels = []
    for r in top:
        p = by_stem[r["photo"]]
        rgb, scale = to_working(read_rgb(p.image_path), a.short_side)
        prm = Params(min_area_frac=a.min_area_frac, short_side=a.short_side, sigma=a.review_sigma, z_thresh=a.review_z, min_dev_deg=a.min_dev)
        sc = compute_scores(rgb, scale, prm, edge_exclude(rgb.shape[:2], a.edge_frac))
        masks, regs = extract(sc, prm)
        ov, _ = resize_long_side(render_overlay(sc, masks, regs), 640)
        bar = np.full((24, ov.shape[1], 3), 255, np.uint8)
        cv2.putText(bar, f"{p.stem[-12:]} {r['device'].split('|')[1]} n={r['n_yellow']}", (4, 17),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1, cv2.LINE_AA)
        panels.append(np.vstack([bar, ov]))
    if panels:
        cols = 3
        ph, pw = max(x.shape[0] for x in panels), max(x.shape[1] for x in panels)
        nrows = -(-len(panels) // cols)
        canvas = np.full((ph * nrows, pw * cols, 3), 255, np.uint8)
        for j, pn in enumerate(panels):
            rr, cc_ = divmod(j, cols)
            canvas[rr * ph:rr * ph + pn.shape[0], cc_ * pw:cc_ * pw + pn.shape[1]] = pn
        cv2.imwrite(str(run / "review_flagged.jpg"), cv2.cvtColor(canvas, cv2.COLOR_RGB2BGR))
        print(f"\nReview sheet: {run / 'review_flagged.jpg'}  (red = yellowing region, blue tint = excluded shadow)")
    print(f"Wrote calibration.csv, device_stats.csv, false_alarm_summary.csv to {run}")


if __name__ == "__main__":
    main()