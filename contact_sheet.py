from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

PW, PH, LH, COLS, ROWS = 320, 240, 28, 3, 5   # panel size, label height; 15 pairs per sheet
EXT = {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".npy"}


def _result(res, orig):
    """'After' panel: the result drawn over the original. res = label-map/mask file, or a folder of per-instance masks."""
    files = [res] if res.is_file() else sorted(f for f in res.rglob("*") if f.suffix.lower() in EXT)
    lab = None
    for k, f in enumerate(files, 1):
        a = np.squeeze(np.load(f, allow_pickle=True) if f.suffix == ".npy" else np.array(Image.open(f)))
        if a.ndim == 3 and len(files) == 1:                   # already an RGB visualization
            return Image.fromarray(a.astype(np.uint8)).convert("RGB")
        a = a.astype(int)
        lab = np.zeros(a.shape, int) if lab is None else lab
        lab = np.where(a > 0, a if len(files) == 1 else k, lab)   # label map as-is, or one label per mask file
    pal = np.random.default_rng(0).integers(60, 256, (lab.max() + 1, 3), dtype=np.uint8)
    pal[0] = 0
    rgb = pal[lab].astype(float)
    if orig is not None:
        base = np.array(orig.resize(lab.shape[::-1])).astype(float)
        rgb = np.where(lab[..., None] > 0, 0.5 * base + 0.5 * rgb, base)
    return Image.fromarray(rgb.astype(np.uint8))


def make_sheets(pairs, out_dir, prefix):
    """pairs: list of (original_path | None, result_path). Writes <prefix>_NN.jpg sheets to out_dir."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    per, cw, ch = COLS * ROWS, 2 * PW, PH + LH
    for s in range(0, len(pairs), per):
        sheet = Image.new("RGB", (COLS * cw, ROWS * ch), "white")
        d = ImageDraw.Draw(sheet)
        for i, (orig, res) in enumerate(pairs[s:s + per]):
            x, y = (i % COLS) * cw, (i // COLS) * ch
            try:
                o = Image.open(orig).convert("RGB") if orig else None
                for k, im in enumerate([o, _result(res, o)]):
                    if im is None:
                        continue
                    im = im.copy()
                    im.thumbnail((PW - 8, PH - 8))
                    sheet.paste(im, (x + k * PW + (PW - im.width) // 2, y + (PH - im.height) // 2))
            except Exception as e:
                d.text((x + 8, y + 8), f"ERROR: {e}", fill="red")
            d.rectangle([x, y, x + cw - 1, y + ch - 1], outline="#bbbbbb")
            d.text((x + 6, y + PH + 8), f"{s + i + 1:03d} {Path(res).name}", fill="black")
        sheet.save(out_dir / f"{prefix}_{s // per + 1:02d}.jpg", quality=85)
