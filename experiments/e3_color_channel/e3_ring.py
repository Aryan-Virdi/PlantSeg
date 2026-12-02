"""Halo ring test: is the yellow-ward score higher just OUTSIDE labeled necrosis boxes than in far-away canopy?

Ground-truth boxes are excluded from the baseline, smoothing and detection (pixel subtraction). For each box,
the ring is a band around it (width = margin_frac * box size, at least `min-margin` px); the control is canopy farther
than 2x that margin from every box. A positive delta supports the idea that the channel responds to the yellowing
that surrounds necrosis. Tiny halos hidden INSIDE the box can't be tested this way; this is a weak check, not proof.
"""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

import cv2
import numpy as np

import e3_color_channel.color_channel as cc
from e3_color_channel.color_channel import Params, boxes_mask, compute_scores, to_working
from e1_mask_selection.common import DEFAULT_COCO, DEFAULT_IMAGES, DEFAULT_MANIFEST, device_proxy, load_photos, new_run_dir, read_rgb

HERE = Path(__file__).resolve().parent


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    ap.add_argument("--coco", type=Path, default=DEFAULT_COCO)
    ap.add_argument("--images", type=Path, default=DEFAULT_IMAGES)
    ap.add_argument("--splits", nargs="*", default=["valid", "val", "test"])
    ap.add_argument("--sigmas", type=float, nargs="+", default=[3, 6, 12, 24])
    ap.add_argument("--z", type=float, default=2.5)
    ap.add_argument("--min-dev", type=float, default=3.0)
    ap.add_argument("--short-side", type=int, default=1000)
    ap.add_argument("--min-area-frac", type=float, default=0.0005,
                    help="smallest region kept, as a fraction of the working image (0.0005 = ~660 px at 1000x1330)")
    ap.add_argument("--margin-frac", type=float, default=0.5)
    ap.add_argument("--min-margin", type=float, default=12.0)
    ap.add_argument("--min-px", type=int, default=80)
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()

    photos = [p for p in load_photos(a.coco, a.images, a.manifest)
              if p.image_path and p.boxes and (not a.splits or p.split in a.splits)]
    if a.limit:
        photos = photos[: a.limit]
    run = new_run_dir(HERE / "runs")
    rows = []
    for i, p in enumerate(photos, 1):
        rgb, scale = to_working(read_rgb(p.image_path), a.short_side)
        h, w = rgb.shape[:2]
        allbox = boxes_mask(p.boxes, (h, w), scale)
        dist = cv2.distanceTransform((~allbox).astype(np.uint8), cv2.DIST_L2, 3)
        dev = device_proxy(p.stem, p.width, p.height)
        for sigma in a.sigmas:
            prm = Params(min_area_frac=a.min_area_frac, short_side=a.short_side, sigma=sigma, z_thresh=a.z, min_dev_deg=a.min_dev)
            sc = compute_scores(rgb, scale, prm, exclude=allbox)
            if sc.skipped:
                continue
            scoreable = sc.roi & sc.valid & (sc.support > prm.min_support)
            yellow_px = (sc.score > a.z) & (sc.dev > a.min_dev) & (sc.hue_s >= prm.brown_angle)
            for bi, (x1, y1, x2, y2) in enumerate(p.boxes):
                bw, bh = (x2 - x1) * scale, (y2 - y1) * scale
                margin = max(a.margin_frac * max(bw, bh), a.min_margin)
                xa, ya = int(max(0, x1 * scale - 3 * margin)), int(max(0, y1 * scale - 3 * margin))
                xb, yb = int(min(w, x2 * scale + 3 * margin)), int(min(h, y2 * scale + 3 * margin))
                sl = (slice(ya, yb), slice(xa, xb))
                d = dist[sl]
                ring = scoreable[sl] & (d > 0) & (d <= margin)
                ctrl = scoreable & (dist > 2 * margin)
                if ring.sum() < a.min_px or ctrl.sum() < a.min_px:
                    continue
                zs_ring = sc.score[sl][ring]
                zs_ctrl = sc.score[ctrl]
                rows.append({"photo": p.stem, "device": dev, "split": p.split, "box": bi, "sigma": sigma,
                             "ring_px": int(ring.sum()), "ring_z": round(float(zs_ring.mean()), 3),
                             "ctrl_z": round(float(zs_ctrl.mean()), 3),
                             "delta_z": round(float(zs_ring.mean() - zs_ctrl.mean()), 3),
                             "ring_yellow_frac": round(float(yellow_px[sl][ring].mean()), 4),
                             "ctrl_yellow_frac": round(float(yellow_px[ctrl].mean()), 4)})
        if i % 10 == 0 or i == len(photos):
            print(f"  {i}/{len(photos)} photos")

    if not rows:
        raise SystemExit("No boxes had enough ring/control pixels.")
    with open(run / "ring.csv", "w", newline="", encoding="utf-8") as f:
        wr = csv.DictWriter(f, fieldnames=list(rows[0]))
        wr.writeheader()
        wr.writerows(rows)

    print(f"\nRing vs far-canopy control, z>{a.z} (boxes with enough pixels: counted per sigma)")
    print(f"{'sigma':>6} {'boxes':>6} {'median dz':>10} {'% dz>0':>8} {'% ring yellow>ctrl':>19} {'median ring yellow':>19} {'median ctrl yellow':>19}")
    for sigma in a.sigmas:
        rs = [r for r in rows if r["sigma"] == sigma]
        if not rs:
            continue
        dz = np.array([r["delta_z"] for r in rs])
        ry = np.array([r["ring_yellow_frac"] for r in rs])
        cy = np.array([r["ctrl_yellow_frac"] for r in rs])
        print(f"{sigma:>6g} {len(rs):>6} {np.median(dz):10.2f} {100 * np.mean(dz > 0):8.0f} {100 * np.mean(ry > cy):19.0f} "
              f"{np.median(ry):19.3f} {np.median(cy):19.3f}")
    print(f"\nWrote {run / 'ring.csv'}")


if __name__ == "__main__":
    main()