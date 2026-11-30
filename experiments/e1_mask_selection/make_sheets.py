"""Blind overlay contact sheets for pass/fail rating.

Each panel shows the photo with the candidate mask outlined. Panels carry only a random ID (R001...);
the key mapping ID -> (photo, candidate) is written to key.csv, so rate first and open the key afterwards.
Fill ratings.csv: pass = 1/0, tags = semicolon list from: soil_leak ; lost_diseased ; shadow_gap ; weed
"""
from __future__ import annotations

import argparse
import csv
import random
from pathlib import Path

import cv2
import numpy as np

from common import latest_run_dir, read_rgb, resize_long_side

TAGS = ["soil_leak", "lost_diseased", "shadow_gap", "weed"]


def panel(rgb, mask, pid, width=620):
    img, _ = resize_long_side(rgb, width)
    h, w = img.shape[:2]
    m = cv2.resize(mask.astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST)
    out = img.copy()
    tint = np.zeros_like(out)
    tint[..., 1] = 255
    out = np.where(m[..., None] > 0, (0.82 * out + 0.18 * tint).astype(np.uint8), out)
    cnts, _ = cv2.findContours(m, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(out, cnts, -1, (255, 0, 255), 2)
    cv2.rectangle(out, (0, 0), (92, 34), (255, 255, 255), -1)
    cv2.putText(out, pid, (6, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 0), 2, cv2.LINE_AA)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", type=Path, default=None, help="run folder (default: latest)")
    ap.add_argument("--candidates", nargs="+", default=None)
    ap.add_argument("--photos-file", type=Path, default=None, help="text file, one photo stem per line")
    ap.add_argument("--sample", type=int, default=12, help="if no photos-file: random photos from --pool")
    ap.add_argument("--pool", choices=["report", "train", "all"], default="report",
                    help="report = valid+test (for final ratings), train = dev photos (for tuning)")
    ap.add_argument("--lowest-canopy", type=int, default=0,
                    help="include the N photos with the lowest canopy fraction (where soil is visible) before random fill")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--cols", type=int, default=3)
    ap.add_argument("--rows", type=int, default=3)
    a = ap.parse_args()

    run = a.run or latest_run_dir()
    with open(run / "photos.csv", newline="", encoding="utf-8") as f:
        photos = {r["photo"]: r for r in csv.DictReader(f)}
    cands = a.candidates or sorted(p.name for p in (run / "masks").iterdir() if p.is_dir())
    rng = random.Random(a.seed)

    if a.photos_file:
        stems = [s.strip() for s in a.photos_file.read_text().splitlines() if s.strip()]
        stems = [s for s in stems if s in photos]
    else:
        want = {"report": ("valid", "val", "test"), "train": ("train",), "all": None}[a.pool]
        pool = [s for s, r in photos.items() if want is None or r["split"] in want] or list(photos)
        low = []
        if a.lowest_canopy:
            key = f"canopy_frac_{cands[0]}"
            ranked = sorted((x for x in pool if photos[x].get(key, "") != ""), key=lambda x: float(photos[x][key]))
            low = ranked[: a.lowest_canopy]
        rest = [x for x in pool if x not in low]
        stems = low + rng.sample(rest, min(max(a.sample - len(low), 0), len(rest)))

    items = [(s, c) for s in stems for c in cands if (run / "masks" / c / f"{s}.png").exists()]
    rng.shuffle(items)
    key = [{"id": f"R{i:03d}", "photo": s, "candidate": c} for i, (s, c) in enumerate(items, 1)]

    per = a.cols * a.rows
    for page, start in enumerate(range(0, len(key), per), 1):
        chunk = key[start:start + per]
        panels = []
        for k in chunk:
            rgb = read_rgb(Path(photos[k["photo"]]["image_path"]))
            mask = cv2.imread(str(run / "masks" / k["candidate"] / f"{k['photo']}.png"), cv2.IMREAD_GRAYSCALE) > 0
            rgb, _ = resize_long_side(rgb, 1536)
            panels.append(panel(rgb, mask, k["id"]))
        ph = max(p.shape[0] for p in panels)
        pw = max(p.shape[1] for p in panels)
        canvas = np.full((ph * a.rows, pw * a.cols, 3), 255, np.uint8)
        for j, p in enumerate(panels):
            r, c = divmod(j, a.cols)
            canvas[r * ph:r * ph + p.shape[0], c * pw:c * pw + p.shape[1]] = p
        cv2.imwrite(str(run / f"sheet_{page:02d}.jpg"), cv2.cvtColor(canvas, cv2.COLOR_RGB2BGR))

    with open(run / "key.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["id", "photo", "candidate"])
        w.writeheader()
        w.writerows(key)
    with open(run / "ratings.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["id", "pass", "tags", "notes"])
        for k in key:
            w.writerow([k["id"], "", "", ""])
    print(f"{len(key)} items, {-(-len(key)//per)} sheet(s) in {run}")
    print(f"Rate in {run / 'ratings.csv'} (pass=1/0; tags from {TAGS}); do not open key.csv until done.")


if __name__ == "__main__":
    main()