"""Crops of the lowest-coverage ground-truth boxes, with the candidate mask outlined, to see WHY boxes fail:
label oddities, canopy-edge/soil boxes, or genuinely lost diseased tissue."""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

import cv2
import numpy as np

from common import (DEFAULT_COCO, DEFAULT_IMAGES, DEFAULT_MANIFEST, latest_run_dir, load_photos,
                    read_rgb, resize_long_side)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", type=Path, default=None)
    ap.add_argument("--candidate", default="exg")
    ap.add_argument("--n", type=int, default=24)
    ap.add_argument("--cols", type=int, default=4)
    ap.add_argument("--splits", nargs="*", default=None)
    ap.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    ap.add_argument("--coco", type=Path, default=DEFAULT_COCO)
    ap.add_argument("--images", type=Path, default=DEFAULT_IMAGES)
    a = ap.parse_args()
    run = a.run or latest_run_dir()
    col = f"cov_{a.candidate}"

    rows = list(csv.DictReader(open(run / "boxes.csv", newline="", encoding="utf-8")))
    rows = [r for r in rows if r.get(col, "") != "" and (not a.splits or r["split"] in a.splits)]
    rows.sort(key=lambda r: float(r[col]))
    rows = rows[: a.n]
    photos = {p.stem: p for p in load_photos(a.coco, a.images, a.manifest)}

    panels = []
    for r in rows:
        p = photos[r["photo"]]
        box = p.boxes[int(r["box_idx"])]
        img = read_rgb(p.image_path)
        H, W = img.shape[:2]
        m = cv2.imread(str(run / "masks" / a.candidate / f"{p.stem}.png"), cv2.IMREAD_GRAYSCALE)
        m = cv2.resize((m > 0).astype(np.uint8), (W, H), interpolation=cv2.INTER_NEAREST)
        x1, y1, x2, y2 = box
        pad = max(0.6 * max(x2 - x1, y2 - y1), 60)
        cx1, cy1 = int(max(0, x1 - pad)), int(max(0, y1 - pad))
        cx2, cy2 = int(min(W, x2 + pad)), int(min(H, y2 + pad))
        crop, cm = img[cy1:cy2, cx1:cx2].copy(), m[cy1:cy2, cx1:cx2]
        cnts, _ = cv2.findContours(cm, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(crop, cnts, -1, (255, 0, 255), 2)
        cv2.rectangle(crop, (int(x1 - cx1), int(y1 - cy1)), (int(x2 - cx1), int(y2 - cy1)), (255, 255, 0), 2)
        crop, _ = resize_long_side(crop, 360, cv2.INTER_AREA)
        if max(crop.shape[:2]) < 360:
            s = 360 / max(crop.shape[:2])
            crop = cv2.resize(crop, None, fx=s, fy=s, interpolation=cv2.INTER_LINEAR)
        bar = np.full((26, crop.shape[1], 3), 255, np.uint8)
        cv2.putText(bar, f"{p.stem[-10:]} b{r['box_idx']} {r['split']} cov={float(r[col]):.2f}", (4, 19),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1, cv2.LINE_AA)
        panels.append(np.vstack([bar, crop]))

    if not panels:
        raise SystemExit("No boxes found for that candidate/split.")
    ph, pw = max(p.shape[0] for p in panels), max(p.shape[1] for p in panels)
    nrows = -(-len(panels) // a.cols)
    canvas = np.full((ph * nrows, pw * a.cols, 3), 255, np.uint8)
    for j, p in enumerate(panels):
        rr, cc = divmod(j, a.cols)
        canvas[rr * ph:rr * ph + p.shape[0], cc * pw:cc * pw + p.shape[1]] = p
    out = run / f"failures_{a.candidate}.jpg"
    cv2.imwrite(str(out), cv2.cvtColor(canvas, cv2.COLOR_RGB2BGR))
    print(f"Wrote {out}  (yellow = ground-truth box, magenta = mask outline)")


if __name__ == "__main__":
    main()