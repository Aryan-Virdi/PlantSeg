"""Step 0: verify paths and learn the formats before any experiment runs.

Prints (1) manifest/COCO/image consistency, (2) what the ZeroPlantSeg output folders actually contain.
Paste the output back so the teacher-union adapter can be written against the real stage-1 format.
"""
from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path

import cv2

from common import (DEFAULT_COCO, DEFAULT_IMAGES, DEFAULT_MANIFEST, ROOT, canonical_stem,
                    device_proxy, load_manifest, load_photos)


def summarize_dir(d: Path, label: str, stems, max_list=8):
    print(f"\n[{label}] {d}")
    if not d.exists():
        print("  MISSING")
        return
    entries = sorted(d.iterdir())
    print(f"  {len(entries)} entries; first {min(max_list, len(entries))}: {[e.name for e in entries[:max_list]]}")
    exts = Counter(p.suffix.lower() for p in d.rglob("*") if p.is_file())
    print(f"  file extensions (recursive): {dict(exts)}")
    hits = [p for p in d.rglob("*") if any(s in p.name or s in str(p.parent.name) for s in stems)]
    print(f"  paths mentioning the sample photo stems: {len(hits)}")
    for p in hits[:max_list]:
        print(f"    {p.relative_to(d)}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    ap.add_argument("--coco", type=Path, default=DEFAULT_COCO)
    ap.add_argument("--images", type=Path, default=DEFAULT_IMAGES)
    ap.add_argument("--zps-output", type=Path, default=ROOT / "output")
    ap.add_argument("--photos-dir", type=Path, default=None, help="directory passed to run_zps.py")
    ap.add_argument("--sample", type=int, default=3)
    a = ap.parse_args()

    print(f"PlantSeg root guess: {ROOT}")
    for label, p in [("manifest", a.manifest), ("coco", a.coco), ("images dir", a.images)]:
        print(f"  {label}: {p}  exists={p.exists()}")

    manifest = load_manifest(a.manifest) if a.manifest.exists() else {}
    splits = Counter(v["split"] for v in manifest.values())
    print(f"\nManifest: {len(manifest)} stems, splits={dict(splits)}")

    photos = load_photos(a.coco, a.images, a.manifest)
    n_boxes = sum(len(p.boxes) for p in photos)
    print(f"COCO: {len(photos)} images, {n_boxes} boxes")
    print(f"  images with a split from manifest: {sum(p.split != 'unknown' for p in photos)}")
    print(f"  images whose file was found:       {sum(p.image_path is not None for p in photos)}")
    mism = 0
    for p in photos:
        if p.image_path is None:
            continue
        im = cv2.imread(str(p.image_path), cv2.IMREAD_COLOR)
        if im is not None and (im.shape[1], im.shape[0]) != (p.width, p.height):
            mism += 1
            if mism <= 5:
                print(f"  SIZE MISMATCH {p.stem}: file {im.shape[1]}x{im.shape[0]} vs COCO {p.width}x{p.height}")
    print(f"  size mismatches (file vs COCO): {mism}")
    sizes = Counter((p.width, p.height) for p in photos)
    print(f"  image sizes (a rough device proxy): {dict(sizes.most_common(10))}")
    dev = Counter(device_proxy(p.stem, p.width, p.height) for p in photos)
    print(f"  device proxy (file-name pattern | size): {dict(dev.most_common())}")
    split_box = Counter()
    for p in photos:
        split_box[p.split] += len(p.boxes)
    print(f"  boxes per split: {dict(split_box)}")
    no_box = sum(1 for p in photos if not p.boxes)
    print(f"  photos with zero boxes: {no_box}")

    stems = [p.stem for p in photos[: a.sample]]
    if a.photos_dir:
        d = a.photos_dir
        files = [f for f in d.iterdir() if f.is_file()] if d.exists() else []
        print(f"\nOriginal photos dir {d}: exists={d.exists()}, {len(files)} files")
        names = {canonical_stem(f.name) for f in files}
        print(f"  COCO stems present among originals: {sum(p.stem in names for p in photos)}/{len(photos)}")
    for sub in ("_input", "mask_collection", "leaf_instance_seg", "plant_instance_seg"):
        summarize_dir(a.zps_output / sub, sub, stems)
    print("\nDone. Paste everything above back into the chat.")


if __name__ == "__main__":
    main()