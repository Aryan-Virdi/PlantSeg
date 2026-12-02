"""Run ZeroPlantSeg's first two stages (mask_collection, leaf_instance_seg) one image at a time, merge each image's tile
masks back to its original size (merged_masks/), and build before/after contact sheets for the batch.

python run_zps.py --images ~/Documents/cse-404-dataset/four-aryan_dataset_clean_oriented --limit 10      # quick trial
~/datasets/four-aryan_dataset_clean_oriented
python run_zps.py --images ... --offset 40 --limit 20       # images 40..59 of the sorted folder (0-based)
python run_zps.py --images ... --resume                     # continue at "next --offset" of the newest resume_*.txt
python run_zps.py --images ... --offset 40 --limit 20 --merge-only --min-area 0.002   # re-merge at a new threshold, no GPU
CTRL-C once: finish the current image, then stop. CTRL-C twice: abort now (the unfinished image is redone next time).
"""
import argparse
import os
import shutil
import signal
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image

from contact_sheet import make_sheets

ROOT = Path(__file__).resolve().parent
ZPS = ROOT / "ZeroPlantSeg"


def boxes(w, h):
    """Crop boxes of the overlapping square tiles of a w x h photo (side = short edge, evenly spaced along the long edge)."""
    s, L = min(w, h), max(w, h)
    k = -(-L // s)                                                 # ceil, e.g. 4160x1872 -> 3 tiles
    return [(x, 0, x + s, s) if w >= h else (0, x, s, x + s)
            for x in (round(i * (L - s) / max(k - 1, 1)) for i in range(k))]


def tiles(im, n):
    """ZeroPlantSeg assumes square 1024x1024 inputs: crop each box and resize to n x n (aspect ratio kept, no padding)."""
    return [im.crop(b).resize((n, n), Image.LANCZOS) for b in boxes(*im.size)]


ap = argparse.ArgumentParser()
ap.add_argument("--images", required=True, type=Path, help="flat folder of input images")
ap.add_argument("--name", help="run name (default: images folder name)")
ap.add_argument("--config", default="phenobench", choices=["phenobench", "growliflower", "sb20"],
                help="which ZeroPlantSeg/configs/<name>.yaml to use")
ap.add_argument("--mode", default="test", choices=["val", "test"], help="only used by ZeroPlantSeg to name its output folders")
ap.add_argument("--ext", default=".jpg", help="image extension")
ap.add_argument("--size", type=int, default=1024, help="tile size ZeroPlantSeg expects (its yaml output_img_size)")
ap.add_argument("--offset", type=int, help="index (0-based, sorted filenames) of the first image to process; beats --resume")
ap.add_argument("--limit", type=int, help="process at most N images, counted from --offset")
ap.add_argument("--resume", action="store_true", help="start at the 'next --offset' of the newest resume_*.txt of this run")
ap.add_argument("--min-area", type=float, default=0.001, help="drop leaf instances smaller than this fraction of a tile before the union")
ap.add_argument("--out", type=Path, default=ROOT / "outputs")
ap.add_argument("--sheets-only", action="store_true", help="skip ZeroPlantSeg; rebuild the sheets of the selected images from existing outputs")
ap.add_argument("--merge-only", action="store_true", help="skip ZeroPlantSeg; rebuild merged_masks of the selected images from existing outputs")
a = ap.parse_args()

images = a.images.expanduser().resolve()
files = sorted(p for p in images.iterdir() if p.suffix.lower() == a.ext.lower())
run = (a.out / (a.name or images.name)).resolve()
inp, merged, rdir, work = run / "_input", run / "merged_masks", run / "resume", run / "_work"
raw = work / "raw"
common = ["--dataset", a.config, "--mode", a.mode, "--base_path", str(raw)]
# stage folder -> (script, extra args, ZeroPlantSeg's own output subfolder)
STAGES = {"mask_collection": ("leaf_mask_collection.py", ["--dataset_dir", str(work / "input"), "--strip", "*" + a.ext], "leaf_mask"),
          "leaf_instance_seg": ("leaf_segmentation.py", [], "leaf_instance")}


def last_resume():
    """(file name, next offset) of the newest resume file written for this images folder."""
    for f in sorted(rdir.glob("resume_*.txt"), reverse=True):
        kv = dict(l.split(": ", 1) for l in f.read_text().splitlines() if ": " in l)
        if kv.get("images") == str(images) and "next --offset" in kv:
            return f.name, int(kv["next --offset"])


def merge(p, leaf_dir):
    """Union of one image's leaf instances: drop instances under --min-area of a tile, paste each tile back at its place."""
    w, h = Image.open(p).size
    full = np.zeros((h, w), bool)
    for i, (x0, y0, x1, y1) in enumerate(boxes(w, h)):
        f = leaf_dir / f"{p.stem}_t{i}.png"
        if not f.exists():
            print(f"  warning: no leaf mask for {f.name} (counted as empty)")
            continue
        lab = np.array(Image.open(f))
        ids, n = np.unique(lab, return_counts=True)
        keep = ids[(ids > 0) & (n >= a.min_area * lab.size)]
        m = Image.fromarray(np.isin(lab, keep).astype(np.uint8) * 255).resize((x1 - x0, y1 - y0), Image.NEAREST)
        full[y0:y1, x0:x1] |= np.array(m) > 0                      # overlapping tiles: plain OR
    merged.mkdir(parents=True, exist_ok=True)
    tmp = merged / f"{p.stem}.tmp.png"                             # atomic: the final file only appears once complete
    Image.fromarray(full).save(tmp, format="PNG")
    os.replace(tmp, merged / f"{p.stem}.png")


def put(src, dst):
    """Move src to dst, replacing whatever was there from an earlier run."""
    if dst.is_dir():
        shutil.rmtree(dst)
    shutil.move(str(src), str(dst)) if src.is_dir() else os.replace(src, dst)


def run_stage(script, extra):
    # sitecustomize.py (NumPy aliases; CUDA -> MPS/CPU shim only when CUDA is missing) + the bundled GroundingDINO fork as `groundingdino`
    env = {**os.environ, "PYTHONPATH": os.pathsep.join([str(ROOT), str(ZPS / "GroundingDINO")]),
           **({"PYTORCH_ENABLE_MPS_FALLBACK": "1"} if sys.platform == "darwin" else {})}
    # own process group / session: the first CTRL-C reaches only this script, so the stage keeps running until the image is done
    kw = {"creationflags": subprocess.CREATE_NEW_PROCESS_GROUP} if os.name == "nt" else {"start_new_session": True}
    proc = subprocess.Popen([sys.executable, script, *common, *extra], cwd=ZPS, env=env, **kw)
    try:
        while proc.poll() is None:
            time.sleep(0.5)                                        # polling (not wait()) so a second CTRL-C gets through on Windows
    finally:
        if proc.poll() is None:                                    # aborted: don't leave ZeroPlantSeg running
            proc.kill()
            proc.wait()
    if proc.returncode:
        raise RuntimeError(f"{script} exited with code {proc.returncode}")


def process(p):
    """Tile -> both stages -> merged mask -> file the outputs. Only after this returns does the image count as finished."""
    shutil.rmtree(work, ignore_errors=True)                        # also drops leftovers of an interrupted image
    (work / "input").mkdir(parents=True)
    for i, t in enumerate(tiles(Image.open(p).convert("RGB"), a.size)):
        t.save(work / "input" / f"{p.stem}_t{i}{a.ext}", quality=95)
    for script, extra, _ in STAGES.values():
        run_stage(script, extra)
    leaf = raw / "leaf_instance" / a.config / a.mode
    if not any(leaf.glob("*.png")):
        raise RuntimeError("leaf_segmentation.py produced no leaf mask for any tile")
    merge(p, leaf)                                                 # first: if anything below is cut short the image is just redone
    for stage, (_, _, sub) in STAGES.items():
        (run / stage).mkdir(parents=True, exist_ok=True)
        src = raw / sub / a.config / a.mode
        for d in (src.iterdir() if src.is_dir() else []):
            put(d, run / stage / d.name)
    inp.mkdir(exist_ok=True)                                       # tiles stay: the contact sheets need them
    for f in (work / "input").iterdir():
        put(f, inp / f.name)
    shutil.rmtree(work, ignore_errors=True)


def sheets(idxs):
    if not idxs:
        return print("no finished images in that range, no sheets")
    for stage in STAGES:
        pairs = []
        for i in idxs:
            p = files[i]
            for t in range(len(boxes(*Image.open(p).size))):
                name = f"{p.stem}_t{t}"
                res = next((r for r in (run / stage / name, run / stage / f"{name}.png") if r.exists()), None)
                if res:
                    pairs.append((inp / f"{name}{a.ext}", res))
        make_sheets(pairs, run / "contact_sheets", f"{stage}_{idxs[0]:04d}-{idxs[-1]:04d}")
        print(f"[{stage}] {len(pairs)} tiles -> {run / 'contact_sheets'}")


# ---- which images
offset = a.offset
if offset is None:
    offset, found = 0, a.resume and last_resume()
    if found:
        offset = found[1]
        print(f"resuming at --offset {offset} (from {found[0]})")
    elif a.resume:
        print("no resume file for this images folder yet, starting at 0")
if not files:
    sys.exit(f"no {a.ext} images in {images}")
if not 0 <= offset < len(files):
    sys.exit(f"--offset {offset} is outside 0..{len(files) - 1}" + (" (the whole dataset is already done)" if offset == len(files) else ""))
end = len(files) if a.limit is None else min(len(files), offset + a.limit)
batch = range(offset, end)

if a.sheets_only:
    sheets([i for i in batch if (merged / f"{files[i].stem}.png").exists()])
elif a.merge_only:
    leaf = run / "leaf_instance_seg"
    for i in batch:
        if any((leaf / f"{files[i].stem}_t{t}.png").exists() for t in range(len(boxes(*Image.open(files[i]).size)))):
            merge(files[i], leaf)
            print(f"[{i}] merged {files[i].name}")
else:
    try:
        import torch
        print("device: CUDA" if torch.cuda.is_available() else "WARNING: CUDA is not available, ZeroPlantSeg will fall back to CPU "
              "(on Windows pip's default torch wheel is CPU-only; install the CUDA build)")
    except ImportError:
        print("note: torch is not importable here, cannot check the device")
    (ZPS / "output" / "temp").mkdir(parents=True, exist_ok=True)
    stamp = time.strftime("%Y-%m-%d_%H-%M-%S")
    rf = rdir / f"resume_{stamp}.txt"
    done, stop = [], [0]

    def save_progress(status):
        """Rewritten after every image (atomically), so a crash or kill loses at most the image in flight."""
        nxt = offset + len(done)
        lines = [f"command: python {subprocess.list2cmdline(sys.argv)}", f"started: {stamp}", f"images: {images}",
                 f"total_images: {len(files)}", f"config: {a.config}", f"mode: {a.mode}", f"ext: {a.ext}", f"size: {a.size}",
                 f"min_area: {a.min_area}", f"batch: {offset}..{end - 1}", f"status: {status}",
                 f"last_finished_index: {nxt - 1 if done else 'none'}"]
        lines += [f"last_finished_file: {files[nxt - 1].name}"] if done else []
        lines += [f"next --offset: {nxt}"]
        rdir.mkdir(parents=True, exist_ok=True)
        tmp = rf.with_name(rf.name + ".tmp")
        tmp.write_text("\n".join(lines) + "\n")
        os.replace(tmp, rf)

    def on_sigint(*_):
        stop[0] += 1
        if stop[0] > 1:
            raise KeyboardInterrupt
        print("\nCTRL-C: finishing the current image, then stopping (press again to abort now)", flush=True)

    signal.signal(signal.SIGINT, on_sigint)
    status = "finished"
    save_progress("running")
    try:
        for idx in batch:
            if stop[0]:
                status = "interrupted"
                break
            t0 = time.time()
            process(files[idx])
            done.append(idx)
            save_progress("running")
            print(f"[{idx}] {files[idx].name} done in {time.time() - t0:.0f}s, next --offset {idx + 1}", flush=True)
    except KeyboardInterrupt:
        status = "aborted"
    except Exception as e:
        status = "failed"
        print(f"\n[{idx}] {files[idx].name} FAILED: {e}")
    finally:
        shutil.rmtree(work, ignore_errors=True)
        save_progress(status)
    nxt = offset + len(done)
    print(f"\n{status}: {len(done)} image(s) finished. " + ("Whole dataset done." if nxt >= len(files) else f"Resume with --offset {nxt} (or --resume)")
          + f"\nprogress file: {rf}")
    if done and status != "aborted":
        sheets(done)
    sys.exit(status in ("failed", "aborted"))