"""Shared helpers for the E1 mask-selection experiment.

Layout assumption: this folder lives at <PlantSeg root>/experiments/e1_mask_selection/
Defaults point at ../../Pictures relative to the PlantSeg root; override with CLI flags.
"""
from __future__ import annotations

import csv
import datetime as dt
import json
import re
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]                      # <PlantSeg root>
PICTURES = (ROOT / ".." / ".." / "Pictures").resolve()

DEFAULT_MANIFEST = PICTURES / "split_manifest_1.csv"
DEFAULT_COCO = PICTURES / "training" / "source" / "result.json"
DEFAULT_IMAGES = PICTURES / "training" / "source" / "images"
RUNS_DIR = HERE / "runs"

LS_PREFIX = re.compile(r"^[0-9a-fA-F]{8}__")   # Label Studio export prefix, e.g. e0660690__


def canonical_stem(name: str) -> str:
    """'images/e0660690__IMG2026.jpg' -> 'IMG2026'."""
    base = Path(name).name
    base = LS_PREFIX.sub("", base)
    return Path(base).stem


def name_pattern(stem: str) -> str:
    """'IMG_1234' style vs 'IMG20261024...' style (no underscore) vs anything else."""
    if re.match(r"^IMG_\d+", stem):
        return "IMG_nnnn"
    if re.match(r"^IMG\d{6,}", stem):
        return "IMGnnnnnnnn"
    return "other"


def device_proxy(stem: str, width: int, height: int) -> str:
    return f"{name_pattern(stem)}|{width}x{height}"


@dataclass
class Photo:
    stem: str
    file_name: str
    width: int
    height: int
    boxes: list = field(default_factory=list)   # (x1, y1, x2, y2) in COCO image pixels
    split: str = "unknown"
    image_path: Path | None = None


def load_manifest(path: Path) -> dict:
    """stem -> {'split':..., 'n_boxes':...}. Keys come from original_name and file (prefix stripped)."""
    out = {}
    with open(path, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            for key in ("original_name", "file"):
                if row.get(key):
                    out[canonical_stem(row[key])] = {
                        "split": row.get("split", "unknown"),
                        "n_boxes": row.get("n_boxes", ""),
                    }
    return out


def find_image(images_dir: Path, coco_dir: Path, file_name: str) -> Path | None:
    cands = [images_dir / Path(file_name).name, coco_dir / file_name]
    for c in cands:
        if c.exists():
            return c
    stem = canonical_stem(file_name)
    if images_dir.exists():
        for p in images_dir.iterdir():
            if p.is_file() and canonical_stem(p.name) == stem:
                return p
    return None


def load_photos(coco_path: Path, images_dir: Path, manifest_path: Path | None) -> list[Photo]:
    coco = json.loads(Path(coco_path).read_text(encoding="utf-8"))
    manifest = load_manifest(manifest_path) if manifest_path and Path(manifest_path).exists() else {}
    by_id = {}
    for im in coco["images"]:
        stem = canonical_stem(im["file_name"])
        p = Photo(stem=stem, file_name=im["file_name"], width=int(im["width"]), height=int(im["height"]))
        p.split = manifest.get(stem, {}).get("split", "unknown")
        p.image_path = find_image(Path(images_dir), Path(coco_path).parent, im["file_name"])
        by_id[im["id"]] = p
    for a in coco["annotations"]:
        x, y, w, h = a["bbox"]
        by_id[a["image_id"]].boxes.append((x, y, x + w, y + h))
    return sorted(by_id.values(), key=lambda p: p.stem)


def read_rgb(path: Path) -> np.ndarray:
    bgr = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if bgr is None:
        raise FileNotFoundError(path)
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def resize_long_side(img: np.ndarray, long_side: int, interp=cv2.INTER_AREA):
    h, w = img.shape[:2]
    scale = long_side / max(h, w)
    if scale >= 1.0:
        return img, 1.0
    new = (max(1, round(w * scale)), max(1, round(h * scale)))
    return cv2.resize(img, new, interpolation=interp), scale


def new_run_dir(base: Path = RUNS_DIR) -> Path:
    base.mkdir(parents=True, exist_ok=True)
    today = dt.date.today().isoformat()
    n = 1
    while (base / f"{today}_run-{n}").exists():
        n += 1
    d = base / f"{today}_run-{n}"
    d.mkdir()
    return d


def latest_run_dir(base: Path = RUNS_DIR) -> Path:
    runs = sorted(p for p in base.glob("*_run-*") if p.is_dir())
    if not runs:
        raise SystemExit(f"No runs found in {base}")
    return sorted(runs, key=lambda p: (p.name.split("_run-")[0], int(p.name.split("_run-")[1])))[-1]


def group_by(rows, key):
    d = defaultdict(list)
    for r in rows:
        d[r[key]].append(r)
    return d