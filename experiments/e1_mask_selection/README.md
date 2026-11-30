# E1 - canopy mask selection

Goal: decide whether a cheap vegetation-index mask (ExG / VARI) keeps diseased tissue and rejects soil well
enough to skip ZeroPlantSeg distillation. Everything is CPU-only (OpenCV + NumPy).

Install location: `<PlantSeg root>/experiments/e1_mask_selection/`
Defaults assume `<PlantSeg root>/../../Pictures/` holds `split_manifest_1.csv` and `training/source/{result.json,images/}`.
Every path can be overridden with flags.

## Run order
1. `python inspect_inputs.py --photos-dir <dir given to run_zps.py>`  
   Verifies manifest/COCO/image matching, split names, size mismatches, and lists what
   `output/mask_collection/` really contains. Paste the output back so the teacher-union adapter can be written.
2. `python run_probe.py`  
   Builds ExG and VARI masks for every labeled photo and writes a dated run folder under `runs/`
   (`boxes.csv`, `photos.csv`, `summary.csv`, `params.json`, `masks/<candidate>/`).
   Teacher masks plug in later: `--precomputed teacher=<dir of photo-level <stem>.png masks>`.
3. `python make_sheets.py [--photos-file stems.txt | --sample 12]`  
   Blind overlay sheets (`sheet_XX.jpg`), `ratings.csv` to fill (pass = 1/0, tags = soil_leak; lost_diseased; shadow_gap; weed), and `key.csv` (open only after rating).
4. `python summarize.py`  
   Applies the gates (edit `GATES` at the top) and prints PASS / FAIL / PENDING per candidate.

## Tuning discipline
Thresholds (`--floor`, `--ceil`, `--thresh-mode`) and morphology (`--close-frac`, `--hole-frac`, `--min-comp-frac`) are
starting points. Tune them while looking only at the `dev(train)` rows in `summary.csv`; read the gates from
`report(valid+test)`.

## Known limits
- Index thresholds and morphology defaults are unvalidated guesses.
- Masks are computed at `--work-long-side` (default 1536 px) and boxes are scaled to match.
- The smoke test used synthetic images only; real-photo behavior (feathery canopy, shadows, glare) is untested.