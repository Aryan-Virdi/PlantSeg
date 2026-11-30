
"""E1 probe: build candidate canopy masks per labeled photo and measure how much of each ground-truth
Alternaria box falls inside the mask (coverage = |box ∩ mask| / |box|).

Index masks are not trained on the boxes, so every labeled photo can be used. To avoid tuning leakage:
tune thresholds on the 'train' split, report gates on 'valid'+'test'.
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import cv2
import numpy as np

from candidates import DEFAULT_MORPH, INDEX_CFG, index_mask, load_precomputed
from common import (DEFAULT_COCO, DEFAULT_IMAGES, DEFAULT_MANIFEST, RUNS_DIR, device_proxy, load_photos,
                    new_run_dir, read_rgb, resize_long_side)

SWEEP = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]


def box_coverage(mask: np.ndarray, box, scale: float) -> tuple[float, int]:
    h, w = mask.shape
    x1, y1, x2, y2 = [v * scale for v in box]
    xi1, yi1 = max(0, int(np.floor(x1))), max(0, int(np.floor(y1)))
    xi2, yi2 = min(w, int(np.ceil(x2))), min(h, int(np.ceil(y2)))
    area = max((x2 - x1) * (y2 - y1), 1e-6)
    if xi2 <= xi1 or yi2 <= yi1:
        return 0.0, int(area)
    inside = mask[yi1:yi2, xi1:xi2].sum()
    return float(min(inside / area, 1.0)), int(area)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    ap.add_argument("--coco", type=Path, default=DEFAULT_COCO)
    ap.add_argument("--images", type=Path, default=DEFAULT_IMAGES)
    ap.add_argument("--candidates", nargs="+", default=["exg"],
                    help="exg, vari, fixed-threshold specs like exg@0.06 (label exg_t0.06), optionally with shadow exclusion exg@0.06~sh0.45 (label exg_t0.06_sh0.45); plus names from --precomputed")
    ap.add_argument("--precomputed", nargs="*", default=[], metavar="NAME=DIR",
                    help="photo-level mask PNGs named <stem>.png, e.g. teacher=/path/to/teacher_union")
    ap.add_argument("--work-long-side", type=int, default=1536)
    ap.add_argument("--thresh-mode", choices=["otsu", "fixed"], default="otsu")
    ap.add_argument("--floor", type=float, default=None, help="override index threshold floor (all index candidates)")
    ap.add_argument("--ceil", type=float, default=None, help="override index threshold ceiling")
    ap.add_argument("--close-frac", type=float, default=DEFAULT_MORPH["close_frac"])
    ap.add_argument("--hole-frac", type=float, default=DEFAULT_MORPH["hole_frac"])
    ap.add_argument("--min-comp-frac", type=float, default=DEFAULT_MORPH["min_comp_frac"])
    ap.add_argument("--splits", nargs="*", default=None, help="restrict photos to these splits")
    ap.add_argument("--limit", type=int, default=0, help="debug: only first N photos")
    ap.add_argument("--out-base", type=Path, default=RUNS_DIR)
    a = ap.parse_args()

    pre = dict(s.split("=", 1) for s in a.precomputed)
    spec, cands = {}, []
    for sp in a.candidates:
        sh = None
        sh_txt = ""
        if "~sh" in sp:
            sp, sh_txt = sp.split("~sh", 1)
            sh = float(sh_txt)
        if "@" in sp:
            base, t = sp.split("@", 1)
            label, fixed = f"{base}_t{t}", float(t)
        else:
            base, label, fixed = sp, sp, None
        if sh is not None:
            label += f"_sh{sh_txt}"
        spec[label] = (base, fixed, sh)
        cands.append(label)
    for name in pre:
        if name not in cands:
            cands.append(name)
    morph = {"close_frac": a.close_frac, "hole_frac": a.hole_frac, "min_comp_frac": a.min_comp_frac}

    photos = load_photos(a.coco, a.images, a.manifest)
    photos = [p for p in photos if p.image_path is not None]
    if a.splits:
        photos = [p for p in photos if p.split in a.splits]
    if a.limit:
        photos = photos[: a.limit]
    if not photos:
        raise SystemExit("No photos to process (check paths / splits). Run inspect_inputs.py first.")

    run = new_run_dir(a.out_base)
    for c in cands:
        (run / "masks" / c).mkdir(parents=True, exist_ok=True)
    (run / "params.json").write_text(json.dumps({
        "candidates": cands, "precomputed": pre, "work_long_side": a.work_long_side,
        "thresh_mode": a.thresh_mode, "floor": a.floor, "ceil": a.ceil, "morph": morph,
        "index_defaults": {k: {"floor": v["floor"], "ceil": v["ceil"]} for k, v in INDEX_CFG.items()},
        "n_photos": len(photos)}, indent=2))

    box_rows, photo_rows = [], []
    for i, p in enumerate(photos, 1):
        rgb_full = read_rgb(p.image_path)
        rgb, scale = resize_long_side(rgb_full, a.work_long_side)
        h, w = rgb.shape[:2]
        masks, thrs = {}, {}
        for c in cands:
            if c in pre:
                masks[c] = load_precomputed(Path(pre[c]), p.stem, (h, w))
            else:
                base, fixed_t, sh = spec[c]
                if fixed_t is not None:
                    masks[c], thrs[c] = index_mask(rgb, base, "fixed", fixed_t, None, morph, sh)
                else:
                    masks[c], thrs[c] = index_mask(rgb, base, a.thresh_mode, a.floor, a.ceil, morph, sh)
            if masks[c] is not None:
                cv2.imwrite(str(run / "masks" / c / f"{p.stem}.png"), masks[c].astype(np.uint8) * 255)

        prow = {"photo": p.stem, "split": p.split, "image_path": str(p.image_path), "width": w, "height": h,
                "n_boxes": len(p.boxes),
                "device_proxy": device_proxy(p.stem, p.width, p.height)}
        for c in cands:
            m = masks[c]
            prow[f"canopy_frac_{c}"] = "" if m is None else round(float(m.mean()), 4)
            prow[f"thr_{c}"] = round(thrs[c], 4) if c in thrs else ""
        for ai, ca in enumerate(cands):
            for cb in cands[ai + 1:]:
                ma, mb = masks[ca], masks[cb]
                if ma is None or mb is None:
                    prow[f"iou_{ca}_{cb}"] = ""
                else:
                    u = np.logical_or(ma, mb).sum()
                    prow[f"iou_{ca}_{cb}"] = round(float(np.logical_and(ma, mb).sum() / max(u, 1)), 4)
        photo_rows.append(prow)

        for bi, box in enumerate(p.boxes):
            row = {"photo": p.stem, "split": p.split, "box_idx": bi}
            for c in cands:
                if masks[c] is None:
                    row[f"cov_{c}"] = ""
                else:
                    cov, area = box_coverage(masks[c], box, scale)
                    row[f"cov_{c}"] = round(cov, 4)
                    row["area_px_work"] = area
            box_rows.append(row)
        if i % 10 == 0 or i == len(photos):
            print(f"  {i}/{len(photos)} photos")

    def write(name, rows):
        keys = []
        for r in rows:
            for k in r:
                if k not in keys:
                    keys.append(k)
        with open(run / name, "w", newline="", encoding="utf-8") as f:
            wr = csv.DictWriter(f, fieldnames=keys)
            wr.writeheader()
            wr.writerows(rows)

    write("photos.csv", photo_rows)
    write("boxes.csv", box_rows)

    # summary per candidate x group
    groups = {"dev(train)": lambda r: r["split"] == "train",
              "report(valid+test)": lambda r: r["split"] in ("valid", "val", "test"),
              "all": lambda r: True}
    summ = []
    for c in cands:
        for gname, fn in groups.items():
            vals = [float(r[f"cov_{c}"]) for r in box_rows if fn(r) and r.get(f"cov_{c}", "") != ""]
            if not vals:
                continue
            v = np.array(vals)
            row = {"candidate": c, "group": gname, "n_boxes": len(v), "median_cov": round(float(np.median(v)), 3),
                   "share_cov_ge_0.40": round(float((v >= 0.4).mean()), 3)}
            for t in SWEEP:
                row[f"share_ge_{t:.1f}"] = round(float((v >= t).mean()), 3)
            summ.append(row)
    write("summary.csv", summ)

    print(f"\nRun folder: {run}")
    print(f"{'candidate':10} {'group':20} {'n':>5} {'median':>7} {'>=0.40':>7}")
    for r in summ:
        print(f"{r['candidate']:10} {r['group']:20} {r['n_boxes']:>5} {r['median_cov']:>7} {r['share_cov_ge_0.40']:>7}")


if __name__ == "__main__":
    main()
