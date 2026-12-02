"""Run the color channel on any photos (e.g. your healthy/unhealthy samples) and write overlay + heatmap + records."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2

import e3_color_channel.color_channel as cc
from e3_color_channel.color_channel import Params, compute_scores, extract, render_heat, render_overlay, to_records, to_working
from e1_mask_selection.common import read_rgb

HERE = Path(__file__).resolve().parent


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("images", nargs="+", type=Path)
    ap.add_argument("--out-dir", type=Path, default=HERE / "samples_out")
    ap.add_argument("--short-side", type=int, default=1000)
    ap.add_argument("--min-area-frac", type=float, default=0.0005,
                    help="smallest region kept, as a fraction of the working image (0.0005 = ~660 px at 1000x1330)")
    ap.add_argument("--sigma", type=float, default=6.0)
    ap.add_argument("--z", type=float, default=2.5)
    ap.add_argument("--min-dev", type=float, default=3.0)
    ap.add_argument("--exg-thr", type=float, default=0.06)
    ap.add_argument("--roi-shadow-frac", type=float, default=0.45)
    ap.add_argument("--abs-angle", type=float, default=None)
    a = ap.parse_args()

    p = Params(min_area_frac=a.min_area_frac, short_side=a.short_side, sigma=a.sigma, z_thresh=a.z, min_dev_deg=a.min_dev, exg_thr=a.exg_thr,
               roi_shadow_frac=a.roi_shadow_frac, abs_angle=a.abs_angle)
    a.out_dir.mkdir(parents=True, exist_ok=True)
    stems = [q.stem for q in a.images]
    unique = len(set(stems)) == len(stems)
    for path in a.images:
        rgb, scale = to_working(read_rgb(path), a.short_side)
        sc = compute_scores(rgb, scale, p)
        masks, regions = extract(sc, p)
        stem = path.stem if unique else f"{path.parent.name}_{path.stem}"
        if sc.skipped:
            print(f"{stem}: skipped ({sc.skipped}); ROI {100 * sc.roi.mean():.1f}%")
            continue
        panel = cv2.hconcat([render_overlay(sc, masks, regions), render_heat(sc)])
        cv2.imwrite(str(a.out_dir / f"{stem}_e3.png"), cv2.cvtColor(panel, cv2.COLOR_RGB2BGR))
        recs = to_records(stem, regions, p, kinds=("yellowing", "browning"))
        (a.out_dir / f"{stem}_records.json").write_text(json.dumps(
            {"params": cc.params_dict(p), "baseline_deg": sc.baseline, "spread_deg": sc.spread,
             "records": recs}, indent=2))
        ny = sum(r["kind"] == "yellowing" for r in regions)
        nb = len(regions) - ny
        print(f"{stem}: ROI {100 * sc.roi.mean():.1f}%  valid {100 * sc.valid.mean():.1f}%  "
              f"shadow {100 * sc.shadow.mean():.1f}%  baseline {sc.baseline:.1f} deg (spread {sc.spread:.2f})  "
              f"yellowing regions {ny}, browning regions {nb}")
        for r in regions[:8]:
            print(f"   #{r['id']} {r['kind']}: {r['area_pct_roi']}% of ROI, mean z {r['mean_score']}, hue {r['mean_hue_deg']}")


if __name__ == "__main__":
    main()