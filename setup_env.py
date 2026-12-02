#!/usr/bin/env python3
"""One-command environment setup for ZeroPlantSeg on Windows, Linux or macOS.

Run it inside an activated virtual environment (Python 3.10-3.12), from the folder that contains ZeroPlantSeg/:
    python setup_env.py [--cuda auto|cpu|cu126|...] [--skip-weights] [--force]
Everything pip prints goes to setup.log. Safe to re-run: finished steps are skipped.
"""
import argparse
import ast
import hashlib
import importlib.util
import os
import platform
import shutil
import subprocess
import sys
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent
ZPS = ROOT / "ZeroPlantSeg"
ROOTS = [ZPS, ZPS / "GroundingDINO", ZPS / "OVSeg"]          # where the repo's own modules live
ENTRY = ["leaf_mask_collection", "leaf_segmentation", "plant_segmentation"]
LOG, CONSTRAINTS = ROOT / "setup.log", ROOT / "constraints.txt"
FAILED = []

# Packages the docs omit or pin to CUDA-era versions; the import scan below catches anything else.
BASE = ["pillow", "scipy", "pandas", "matplotlib", "scikit-learn", "opencv-python", "pyyaml", "timm", "h5py", "shapely",
        "tqdm", "fire", "ftfy", "regex", "gdown", "onnx", "onnxruntime", "supervision", "wandb", "addict", "yapf",
        "pycocotools", "open_clip_torch", "segment-anything", "transformers"]
# import name -> PyPI name; only these are auto-installed from the scan (never guess a package name)
PIP = {"cv2": "opencv-python", "yaml": "pyyaml", "sklearn": "scikit-learn", "PIL": "pillow", "skimage": "scikit-image",
       "open_clip": "open_clip_torch", "segment_anything": "segment-anything",
       **{m: m for m in "timm h5py wandb fire pandas ftfy regex tqdm gdown matplotlib onnx onnxruntime supervision shapely "
                        "scipy addict yapf pycocotools einops safetensors omegaconf fvcore iopath tabulate termcolor yacs "
                        "cloudpickle seaborn".split()}}
SPECIAL = {"torch", "torchvision", "numpy", "detectron2", "transformers"}   # dedicated steps below
# (path under ZeroPlantSeg/, url, sha256 prefix to verify)
WEIGHTS = [("weights/sam_vit_h_4b8939.pth", "https://dl.fbaipublicfiles.com/segment_anything/sam_vit_h_4b8939.pth", "4b8939"),
           ("OVSeg/weights/ovseg_clip_l_9a1909.pth", "https://huggingface.co/spaces/facebook/ov-seg/resolve/main/ovseg_clip_l_9a1909.pth",
            "eb5cbc83b922e18241654a19ad4cb836cf4f00169cd5684a4932d8a6f825dd36"),
           ("GroundingDINO/weights/groundingdino_swint_ogc.pth",
            "https://github.com/IDEA-Research/GroundingDINO/releases/download/v0.1.0-alpha/groundingdino_swint_ogc.pth", None),
           ("GroundingDINO/weights/groundingdino_swinb_cogcoor.pth",
            "https://github.com/IDEA-Research/GroundingDINO/releases/download/v0.1.0-alpha2/groundingdino_swinb_cogcoor.pth", None)]
MANUAL = ["OVSeg/weights/ovseg_swinbase_vitL14_ft_mpt.pth"]    # no stable direct URL: fetched by ZeroPlantSeg/ckpt_download.sh


def run(cmd, label, **kw):
    print(f"{label} ...", end=" ", flush=True)
    p = subprocess.run([str(c) for c in cmd], capture_output=True, text=True, **kw)
    with LOG.open("a", encoding="utf-8") as f:
        f.write(f"\n$ {' '.join(map(str, cmd))}\n{p.stdout}{p.stderr}")
    print("ok" if p.returncode == 0 else "FAILED")
    if p.returncode:
        FAILED.append(label)
    return p.returncode == 0


def pip(*args, label):
    return run([sys.executable, "-m", "pip", "install", "-c", CONSTRAINTS, *args], label)


def installed(mod):
    try:
        return importlib.util.find_spec(mod) is not None
    except (ImportError, ValueError):
        return False


def third_party():
    """Walk the import graph from the three entry scripts through the repo's own modules; return
    {top-level third-party module: file that imports it}."""
    def local(mod):
        for r in ROOTS:
            p = r.joinpath(*mod.split("."))
            for f in (p.with_suffix(".py"), p / "__init__.py"):
                if f.exists():
                    return f

    seen, queue, found = set(), [ZPS / f"{e}.py" for e in ENTRY], {}
    while queue:
        f = queue.pop()
        if f in seen:
            continue
        seen.add(f)
        try:
            tree = ast.parse(f.read_text(encoding="utf-8"))
        except (SyntaxError, UnicodeDecodeError):
            continue
        for n in ast.walk(tree):
            if isinstance(n, ast.Import):
                mods = [x.name for x in n.names]
            elif isinstance(n, ast.ImportFrom) and n.level == 0 and n.module:
                mods = [n.module] + [f"{n.module}.{x.name}" for x in n.names]
            else:
                continue
            for m in mods:
                parts = m.split(".")
                queue += [lf for i in range(1, len(parts) + 1) if (lf := local(".".join(parts[:i])))]
                top = parts[0]
                if top not in sys.stdlib_module_names and not any((r / top).is_dir() or (r / f"{top}.py").exists() for r in ROOTS):
                    found.setdefault(top, f)
    return found


def sha_ok(path, sha):
    if not path.exists() or path.stat().st_size < 10**6:
        return False
    if not sha:
        return True
    h, f = hashlib.sha256(), path.open("rb")
    for chunk in iter(lambda: f.read(1 << 20), b""):
        h.update(chunk)
    f.close()
    return h.hexdigest().startswith(sha)


def fetch(rel, url, sha):
    dest = ZPS / rel
    print(f"weights/{dest.name} ...", end=" ", flush=True)
    if sha_ok(dest, sha):
        return print("present")
    try:
        dest.parent.mkdir(parents=True, exist_ok=True)
        tmp = dest.with_name(dest.name + ".part")
        urllib.request.urlretrieve(url, tmp, lambda b, bs, t: print(f"\rweights/{dest.name} ... {b * bs / 1e6:.0f}/{t / 1e6:.0f} MB", end="", flush=True))
        if not sha_ok(tmp, sha):
            tmp.unlink()
            raise ValueError("checksum mismatch")
        tmp.replace(dest)
        print(" ok")
    except Exception as e:
        print(f" FAILED ({e})")
        FAILED.append(f"download {rel} (get it from {url})")


GDINO_ATTN = ZPS / "GroundingDINO/groundingdino/models/GroundingDINO/ms_deform_attn.py"
PLANT_SEG = ZPS / "plant_segmentation.py"
KEYPOINT_CALL = b"clustering_points, mask_ids = get_leaf_root_wls(bgr_img_path, masks_dir, eps, grounding_dino_model)"


def patch(path, old, new, label):
    """Replace `old` with `new` once in a vendored file. Idempotent (skips if `new` is already there); works on bytes and
    follows the file's own line endings."""
    try:
        src = path.read_bytes()
        nl = b"\r\n" if b"\r\n" in src else b"\n"
        new = new.replace(b"\n", nl)
        if new in src:
            return print(f"{label} ... already applied")
        if old not in src:
            raise ValueError(f"expected text not found in {path.name}")
        path.write_bytes(src.replace(old, new, 1))
        print(f"{label} ... ok")
    except Exception as e:
        print(f"{label} ... FAILED ({e})")
        FAILED.append(f"{label}: edit {path.relative_to(ROOT)} by hand")


def patch_vendored():
    # 1) The GroundingDINO fork's compiled CUDA op (_C) is never built here (the fork is imported from PYTHONPATH, not
    #    installed), yet its attention layer calls _C whenever the input is on a GPU: use the pure-PyTorch path unless _C loaded.
    patch(GDINO_ATTN, b"torch.cuda.is_available() and value.is_cuda", b'"_C" in globals() and torch.cuda.is_available() and value.is_cuda',
          "patch GroundingDINO: fall back to PyTorch attention when _C is not built")
    # 2) A leaf whose keypoint calculation failed comes back as a scalar (NaN/None) instead of an (x, y) pair, which breaks
    #    clustering. Drop such leaves (points and mask ids stay aligned) and say so.
    patch(PLANT_SEG, KEYPOINT_CALL, KEYPOINT_CALL + b"""
        # setup_env.py patch: drop leaves whose keypoint is not a finite (x, y) pair
        keep = [i for i, p in enumerate(clustering_points) if np.shape(p) == (2,) and np.all(np.isfinite(p))] if len(clustering_points) == len(mask_ids) else list(range(len(mask_ids)))
        if len(keep) < len(mask_ids):
            print(f"WARNING {img_name}: dropped {len(mask_ids) - len(keep)} of {len(mask_ids)} leaf masks without a valid keypoint")
            clustering_points, mask_ids = np.asarray([clustering_points[i] for i in keep], dtype=float).reshape(-1, 2), [mask_ids[i] for i in keep]""",
          "patch plant_segmentation: drop leaves without a valid keypoint")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cuda", default="auto", help="PyTorch build on Linux/Windows: auto, cpu, or a tag such as cu126")
    ap.add_argument("--skip-weights", action="store_true")
    ap.add_argument("--force", action="store_true", help="allow Python versions outside 3.10-3.12")
    a = ap.parse_args()
    if sys.prefix == sys.base_prefix and not os.environ.get("CONDA_PREFIX"):
        sys.exit("Activate a virtual environment first.")
    if not ZPS.is_dir():
        sys.exit(f"{ZPS} not found: run this from the folder that contains ZeroPlantSeg/.")
    if not (3, 10) <= sys.version_info[:2] <= (3, 12) and not a.force:
        sys.exit(f"Python {platform.python_version()} is untested (old dependencies such as detectron2 fail to build on newer "
                 "versions). Use 3.10-3.12, or pass --force.")
    LOG.write_text("")
    CONSTRAINTS.write_text("numpy<2\ntransformers<5\n")     # old code needs NumPy 1.x; GroundingDINO needs transformers 4.x
    mac = platform.system() == "Darwin"
    if not any(shutil.which(c) for c in ("cc", "gcc", "clang", "cl")):
        print("WARNING: no C/C++ compiler found; detectron2 needs one (macOS: xcode-select --install; Linux: build-essential; "
              "Windows: MSVC Build Tools, or use WSL2).")
    if not shutil.which("git"):
        print("WARNING: git not found; detectron2 is installed from GitHub.")

    pip("-U", "pip", "setuptools", "wheel", label="pip, setuptools, wheel")
    pip("numpy<2", label="numpy<2")
    if not installed("torch"):
        cuda = a.cuda if a.cuda != "auto" else ("cpu" if mac or not shutil.which("nvidia-smi") else "cu126")
        pip("torch", "torchvision", *([] if mac else ["--index-url", f"https://download.pytorch.org/whl/{cuda}"]),
            label=f"PyTorch ({'macOS build, MPS on Apple Silicon' if mac else cuda}; large download)")
    pip(*BASE, label="core packages")
    if not installed("detectron2"):
        pip("--no-build-isolation", "git+https://github.com/facebookresearch/detectron2.git",
            label="detectron2 (compiles from source; several minutes)")

    unresolved = []
    for m, f in sorted(third_party().items()):                  # anything the code imports that is still missing
        if m not in SPECIAL and not installed(m):
            if m in PIP:
                pip(PIP[m], label=f"{PIP[m]} (imported by {f.relative_to(ROOT)})")
            else:
                unresolved.append(f"{m} (imported by {f.relative_to(ROOT)}): unknown PyPI name, install it by hand if the stage needs it")

    if not a.skip_weights:
        for w in WEIGHTS:
            fetch(*w)
        FAILED.extend(f"missing {r}: run ZeroPlantSeg/ckpt_download.sh (Git Bash or WSL on Windows)" for r in MANUAL if not (ZPS / r).exists())

    patch_vendored()
    env = {**os.environ, "PYTHONPATH": os.pathsep.join([str(ROOT), str(ZPS / "GroundingDINO")])}   # same as run_zps.py
    for m in ENTRY:
        run([sys.executable, "-c", f"import {m}"], f"smoke test: import {m}.py", cwd=ZPS, env=env)
    run([sys.executable, "-c", "from transformers import BertModel as B; assert hasattr(B, 'get_extended_attention_mask')"],
        "smoke test: transformers compatible with GroundingDINO")

    print()
    for u in unresolved:
        print("NOTE:", u)
    if FAILED:
        print("FAILED:\n  " + "\n  ".join(FAILED) + f"\nDetails in {LOG}")
    else:
        print("Environment ready. Next: python run_zps.py --images <folder of photos> --limit 2")
    sys.exit(bool(FAILED))


if __name__ == "__main__":
    main()