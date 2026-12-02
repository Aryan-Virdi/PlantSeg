"""Run ZeroPlantSeg's 3 stages on a folder of images, file each stage's output, and build before/after contact sheets.

python run_zps.py --images ~/Documents/cse-404-dataset/four-aryan_dataset_clean_oriented --limit 10   # quick trial
"""
import argparse
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

from PIL import Image

from contact_sheet import make_sheets

ROOT = Path(__file__).resolve().parent


def tiles(im, n):
    """ZeroPlantSeg assumes square 1024x1024 inputs. Cut a photo into overlapping square crops (side = short edge,
    evenly spaced along the long edge) and resize each to n x n: aspect ratio kept, no padding."""
    w, h = im.size
    s, L = min(w, h), max(w, h)
    k = -(-L // s)                                                 # ceil, e.g. 4160x1872 -> 3 tiles
    return [im.crop((x, 0, x + s, s) if w >= h else (0, x, s, x + s)).resize((n, n), Image.LANCZOS)
            for x in (round(i * (L - s) / max(k - 1, 1)) for i in range(k))]

ZPS = ROOT / "ZeroPlantSeg"

ap = argparse.ArgumentParser()
ap.add_argument("--images", required=True, type=Path, help="flat folder of input images")
ap.add_argument("--name", help="run name (default: images folder name)")
ap.add_argument("--config", default="phenobench", choices=["phenobench", "growliflower", "sb20"],
                help="which ZeroPlantSeg/configs/<name>.yaml to use")
ap.add_argument("--mode", default="test", choices=["val", "test"], help="only used by ZeroPlantSeg to name its output folders")
ap.add_argument("--ext", default=".jpg", help="image extension")
ap.add_argument("--size", type=int, default=1024, help="tile size ZeroPlantSeg expects (its yaml output_img_size)")
ap.add_argument("--start", default="mask_collection", choices=["mask_collection", "leaf_instance_seg", "plant_instance_seg"],
                help="resume here after a failed run, reusing earlier stages' output kept in _raw/")
ap.add_argument("--resume", action="store_true", help="with --start 2/3: skip tiles whose output for that stage already exists")
ap.add_argument("--limit", type=int, help="only process the first N images")
ap.add_argument("--out", type=Path, default=ROOT / "outputs")
ap.add_argument("--sheets-only", action="store_true", help="skip ZeroPlantSeg; rebuild sheets from existing outputs")
a = ap.parse_args()

images = a.images.expanduser().resolve()
run = (a.out / (a.name or images.name)).resolve()
inp, raw = run / "_input", run / "_raw"
common = ["--dataset", a.config, "--mode", a.mode, "--base_path", str(raw)]
# stage folder -> (script, extra args, ZeroPlantSeg's own output subfolder)
STAGES = {"mask_collection": ("leaf_mask_collection.py", ["--dataset_dir", str(inp), "--strip", "*" + a.ext], "leaf_mask"),
          "leaf_instance_seg": ("leaf_segmentation.py", [], "leaf_instance"),
          "plant_instance_seg": ("plant_segmentation.py", ["--dataset_dir", str(inp), "--strip", a.ext], "plant_instance")}

if not a.sheets_only:
    shutil.rmtree(inp, ignore_errors=True)
    inp.mkdir(parents=True)
    for p in sorted(p for p in images.iterdir() if p.suffix.lower() == a.ext.lower())[:a.limit]:
        for i, t in enumerate(tiles(Image.open(p).convert("RGB"), a.size)):
            t.save(inp / f"{p.stem}_t{i}{a.ext}", quality=95)
    if a.start == "mask_collection":                  # fresh run: drop leftovers, stale masks from earlier runs break stage 2
        shutil.rmtree(raw, ignore_errors=True)
    (ZPS / "output" / "temp").mkdir(parents=True, exist_ok=True)   # stage 3 writes/reads scratch files relative to ZeroPlantSeg/
    t0 = time.time()
    masks, hid = raw / "leaf_mask" / a.config / a.mode, raw / "_hidden"
    for script, extra, sub in list(STAGES.values())[list(STAGES).index(a.start):]:           # stages 2-3 read stage 1's output from raw/, so move afterwards
        env = {**os.environ, "PYTHONPATH": os.pathsep.join([str(ROOT), str(ZPS / "GroundingDINO")]), "PYTORCH_ENABLE_MPS_FALLBACK": "1"}   # sitecustomize.py (CUDA -> MPS shim) + the bundled GroundingDINO fork as `groundingdino`
        if a.resume and sub != "leaf_mask":            # park the leaf masks of tiles this stage already finished
            done = raw / sub / a.config / a.mode
            for d in (done.iterdir() if done.is_dir() else []):
                if (masks / d.stem).is_dir():
                    hid.mkdir(exist_ok=True)
                    shutil.move(masks / d.stem, hid / d.stem)
        try:
            subprocess.run([sys.executable, script, *common, *extra], cwd=ZPS, check=True, env=env)
        finally:
            for d in list(hid.glob("*")):              # always put them back, even if the stage failed
                shutil.move(d, masks / d.name)
    (run / "_cache").mkdir(exist_ok=True)           # stage 3 drops per-tile .npy files into ZeroPlantSeg/; keep them with the run
    for f in ZPS.glob("*.npy"):
        if f.stat().st_mtime >= t0:
            shutil.move(f, run / "_cache" / f.name)

stems = sorted(((p.stem, p) for p in inp.iterdir()), key=lambda t: -len(t[0]))   # longest first: IMG_10 before IMG_1
for stage, (_, _, sub) in STAGES.items():
    out = run / stage
    if not a.sheets_only:
        shutil.rmtree(out, ignore_errors=True)
        shutil.move(raw / sub / a.config / a.mode, out)
    results = sorted(out.iterdir())
    make_sheets([(next((p for s, p in stems if s in r.name), None), r) for r in results], run / "contact_sheets", stage)
    print(f"[{stage}] {len(results)} results -> {out}")
if not a.sheets_only:
    shutil.rmtree(raw, ignore_errors=True)