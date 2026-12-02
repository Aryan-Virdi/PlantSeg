"""COCO annotations from run_zps.py's merged_masks: one 'canopy' annotation per connected component, at the source photos' size.

python coco_from_masks.py --run outputs/four-aryan_dataset_clean_oriented --images ~/Documents/cse-404-dataset/four-aryan_dataset_clean_oriented
python coco_from_masks.py --run ... --images ... --limit 5 --close 0.03      # tune on a few images and look at coco/preview/

Per image: close small gaps (disk of --close x short side wide) -> keep closing-added pixels only where ExG > --exg (soil and
shadow gaps stay holes) -> drop components under --min-comp of the image -> RLE (holes kept) or polygons (holes lost).
Previews: green = union as merged, blue = added by closing, red = dropped components.
Needs: pip install opencv-python pycocotools
"""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
from pycocotools import mask as mu

ap = argparse.ArgumentParser()
ap.add_argument("--run", required=True, type=Path, help="run folder of run_zps.py (holds merged_masks/)")
ap.add_argument("--images", required=True, type=Path, help="folder with the original photos")
ap.add_argument("--ext", default=".jpg", help="photo extension")
ap.add_argument("--category", default="canopy")
ap.add_argument("--close", type=float, default=0.01, help="closing diameter as a fraction of the image's short side (0 = off)")
ap.add_argument("--exg", type=float, default=0.06, help="ExG threshold (2g-r-b on r+g+b=1) for pixels added by closing (0 = off)")
ap.add_argument("--min-comp", type=float, default=0.001, help="drop components smaller than this fraction of the image area")
ap.add_argument("--format", default="rle", choices=["rle", "polygon"], help="polygon: COCO polygons cannot hold holes")
ap.add_argument("--simplify", type=float, default=2.0, help="polygon simplification in px (polygon format only)")
ap.add_argument("--limit", type=int, help="only the first N masks (for tuning)")
ap.add_argument("--out", type=Path, help="default: <run>/coco/annotations.json")
ap.add_argument("--no-preview", action="store_true")
a = ap.parse_args()

run, images = a.run.expanduser().resolve(), a.images.expanduser().resolve()
out = (a.out or run / "coco" / "annotations.json").expanduser().resolve()
prev = out.parent / "preview"
out.parent.mkdir(parents=True, exist_ok=True)
prev.mkdir(exist_ok=True)


def canopies(m, im):
    """m: union mask (h, w) bool. Returns (final, labels, stats, kept component ids, ids dropped for size)."""
    h, w = m.shape
    final = m
    if a.close > 0:
        r = max(1, round(a.close * min(h, w) / 2))
        near = cv2.distanceTransform((~m).astype(np.uint8), cv2.DIST_L2, 5) <= r              # dilate by a disk of radius r ...
        added = (cv2.distanceTransform(near.astype(np.uint8), cv2.DIST_L2, 5) > r) & ~m         # ... erode back: only gaps narrower than the disk fill
        if a.exg > 0:
            s = im.convert("RGB")
            s.thumbnail((2048, 2048))
            x = np.asarray(s, np.float32)
            veg = (2 * x[..., 1] - x[..., 0] - x[..., 2]) / (x.sum(-1) + 1e-6) > a.exg
            added &= cv2.resize(veg.astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST) > 0
        final = m | added
    n, lab, st, _ = cv2.connectedComponentsWithStats(final.astype(np.uint8), connectivity=8)
    big = st[:, cv2.CC_STAT_AREA] >= a.min_comp * h * w
    return final, lab, st, [i for i in range(1, n) if big[i]]


def preview(im, m, final, lab, keep, name):
    s = im.convert("RGB")
    s.thumbnail((1280, 1280))
    base = np.asarray(s, np.float32).copy()
    kept = np.isin(lab, keep)
    for sel, col in ((kept & m, (0, 255, 0)), (kept & ~m, (0, 128, 255)), (final & ~kept, (255, 0, 0))):
        sel = cv2.resize(sel.astype(np.uint8), s.size, interpolation=cv2.INTER_NEAREST) > 0
        base[sel] = 0.55 * base[sel] + 0.45 * np.array(col, np.float32)
    Image.fromarray(base.astype(np.uint8)).save(prev / f"{name}.jpg", quality=85)


masks = [f for f in sorted((run / "merged_masks").glob("*.png")) if not f.name.endswith(".tmp.png")][:a.limit]
if not masks:
    raise SystemExit(f"no masks in {run / 'merged_masks'}")
coco = {"info": {"description": "ZeroPlantSeg pseudo-labels (union of leaf instances, one annotation per canopy component)"},
        "licenses": [], "categories": [{"id": 1, "name": a.category, "supercategory": "none"}], "images": [], "annotations": []}
empty = []
for f in masks:
    name = f.name[:-4]
    src = images / f"{name}{a.ext}"
    if not src.exists():
        print(f"skip {name}: no {src.name} in {images}")
        continue
    im = Image.open(src)
    m = np.array(Image.open(f)) > 0
    if m.shape != (im.height, im.width):
        raise SystemExit(f"{name}: mask is {m.shape[::-1]} but the photo is {im.size}")
    final, lab, st, keep = canopies(m, im)
    if not a.no_preview:
        preview(im, m, final, lab, keep, name)
    if not keep:
        empty.append(name)
        print(f"{name}: no component left, image left out")
        continue
    img_id = len(coco["images"]) + 1
    coco["images"].append({"id": img_id, "file_name": src.name, "width": im.width, "height": im.height})
    for i in keep:
        if a.format == "rle":
            rle = mu.encode(np.asfortranarray(lab == i, dtype=np.uint8))
            seg = {"size": rle["size"], "counts": rle["counts"].decode("ascii")}
        else:
            cs, _ = cv2.findContours((lab == i).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            seg = [p.ravel().astype(float).tolist() for c in cs if len(p := cv2.approxPolyDP(c, a.simplify, True)) >= 3]
            if not seg:
                continue
        x, y, bw, bh, area = (int(v) for v in st[i])
        coco["annotations"].append({"id": len(coco["annotations"]) + 1, "image_id": img_id, "category_id": 1, "segmentation": seg,
                                    "area": area, "bbox": [x, y, bw, bh], "iscrowd": 0})
    print(f"{name}: {len(keep)} canopies")
out.write_text(json.dumps(coco))
print(f"\n{len(coco['images'])} images, {len(coco['annotations'])} annotations -> {out}" + (f"\nleft out (nothing kept): {len(empty)}" if empty else ""))