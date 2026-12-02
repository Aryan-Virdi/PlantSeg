# E1: Canopy Mask Selection

E1 determines whether a fast, inexpensive vegetation mask can replace or supplement the teacher-based canopy mask produced by ZeroPlantSeg.

This experiment is useful for a simple decision: **can the rest of the segmentation pipeline receive a reliable canopy/region-of-interest mask without running a large distillation or model pipeline?**

## 1. Read This First

### The problem

A plant image can contain soil, weeds, shadows, diseased tissue, and healthy tissue. Some later image-processing methods need to know where the actual plant canopy is so they do not mistake soil or other background for plant content.

E1 compares different ways of creating a binary canopy mask:

- **ExG**: excess green, a pixel-level vegetation index.
- **VARI**: a normalized vegetation index that uses the red, green, and blue channels.
- **Precomputed masks**: a teacher mask or another existing mask, supplied as PNG files.

The first two methods are simple CPU operations. They do not learn from the labeled boxes and require no GPU.

### What "mask" means

A mask is a per-pixel true/false image. In this experiment, pixels classified as canopy are shown with a green tint and a magenta outline in the visual sheets.

An annotation **box** is a rectangular ground-truth label around diseased tissue. A box is not a training mask for this experiment: it is used as an independent way to measure whether a candidate mask covers the labeled plant area.

### What E1 aims to accomplish

E1 answers four questions:

1. Does an ExG or VARI mask cover diseased/annotated tissue?
2. Does it leak onto bare soil or other background?
3. Does it perform consistently across the training, validation, and test splits?
4. Is it close enough to a teacher-produced mask that the expensive model stage can be avoided or reduced?

The default workflow produces pass/fail evidence, but it does not itself prove that a mask is good. Quantitative coverage and blind visual ratings should be considered together.

## 2. Experiment Location and Data Assumptions

The experiment is in:

```text
<PlantSeg root>/experiments/e1_mask_selection/
```

By default, `common.py` assumes the dataset is outside the repository at:

```text
<PlantSeg root>/../../Pictures/
```

It then looks for:

- `split_manifest_1.csv`
- `training/source/result.json`
- `training/source/images/`

The COCO JSON supplies image dimensions and annotation boxes. The manifest supplies train/valid/test split names. Those defaults can be overridden by command-line flags.

Before changing model or threshold code, verify the actual inputs:

```bash
cd <PlantSeg root>/experiments/e1_mask_selection
python inspect_inputs.py
```

If the photos come from a specific ZeroPlantSeg run, also pass that directory:

```bash
python inspect_inputs.py --photos-dir <directory passed to run_zps.py>
```

`inspect_inputs.py` reports:

- Whether the manifest, COCO file, and image directory exist.
- How many COCO images and boxes were found.
- Which splits have been assigned.
- Mismatches between image-file dimensions and COCO dimensions.
- Whether original photos match COCO stems.
- What currently exists in the ZeroPlantSeg output folders.

## 3. Environment Setup

E1 itself only needs Python with NumPy and OpenCV. It can be run before installing the full ZeroPlantSeg environment.

From the PlantSeg root, a virtual environment can be set up with:

```bash
python3 -m venv .venv
source .venv/bin/activate
python setup_env.py --skip-weights
```

`setup_env.py` requires Python 3.10-3.12. The full setup script may install PyTorch and detectron2, which are not needed for E1 mask generation, so a smaller environment is sufficient for this experiment:

```bash
python -m pip install numpy opencv-python
```

Run E1 from this directory so relative imports such as `from candidates import ...` resolve correctly.

## 4. Recommended Workflow

### Step 1: Inspect the inputs

```bash
python inspect_inputs.py
```

Resolve missing paths or image mismatches before measuring masks. The script's output is especially useful if ZeroPlantSeg or a teacher-mask exporter is not yet working.

### Step 2: Build and measure candidate masks

The default run compares ExG and VARI using Otsu thresholding plus the built-in morphology cleanup:

```bash
python run_probe.py
```

To compare explicit fixed-threshold ExG candidates, for example:

```bash
python run_probe.py \
  --candidates exg@0.06 exg@0.06~sh0.45 exg@0.06~sh0.60
```

The syntax is:

- `exg@0.06`: fixed ExG threshold of `0.06`.
- `exg@0.06~sh0.45`: fixed ExG threshold plus shadow exclusion.
- `vari@0.06`: fixed VARI threshold.
- `vari` or `exg`: use that index's mode.

To add a teacher or other precomputed mask:

```bash
python run_probe.py --candidates exg vari \
  --precomputed teacher=/path/to/teacher_union
```

Teacher PNG files must be photo-level masks named `<stem>.png`, where `<stem>` matches the stem from the COCO image name. Pixel values greater than zero are considered canopy.

Every run writes a new dated folder such as:

```text
runs/2026-12-01_run-1/
```

The folder contains:

- `params.json`: all candidate names and parameters used for the run.
- `photos.csv`: one row per photo, canopy fraction, thresholds, and candidate IoUs.
- `boxes.csv`: one row per annotation box and coverage value for each candidate.
- `summary.csv`: aggregate coverage metrics for train, valid+test, and all photos.
- `masks/<candidate>/`: one binary PNG per photo.

To process only one split or a small debugging subset:

```bash
python run_probe.py --splits train --limit 20
```

For custom input locations:

```bash
python run_probe.py \
  --manifest /path/to/split_manifest_1.csv \
  --coco /path/to/result.json \
  --images /path/to/images
```

### Step 3: Sweep fixed thresholds

Use `sweep_threshold.py` only on the development/train split. It measures both annotation coverage and how much of each photo is called canopy:

```bash
python sweep_threshold.py --index exg
python sweep_threshold.py --index vari
```

The sweep writes a `sweep.csv` in a newly created run folder. Read this file before the held-out valid/test groups; it helps reveal a threshold trade-off rather than a threshold value that is overfit to the final report.

### Step 4: Inspect canopy fraction and difficult boxes

Coverage alone can be misleading: an image where every pixel is called canopy will cover every annotation box.

Report this leakage check:

```bash
python canopy_stats.py --run runs/2026-12-01_run-1
```

It prints canopy fractions and threshold values for train and report splits.

To inspect the boxes with the lowest candidate coverage:

```bash
python failure_crops.py \
  --run runs/2026-12-01_run-1 \
  --candidate exg_t0.06 \
  --n 24
```

The output is `failures_<candidate>.jpg`. A yellow outline is the ground-truth box; a magenta outline is the candidate mask. Use it to distinguish a bad label or unusual canopy edge from genuinely missing diseased tissue.

### Step 5: Create blind visual sheets

Create sheets from the held-out report pool:

```bash
python make_sheets.py --run runs/2026-12-01_run-1 --sample 12 --seed 0
```

This produces:

- `sheet_XX.jpg`: randomized, anonymous candidate overlays.
- `ratings.csv`: the file to fill.
- `key.csv`: the mapping from random ID to photo/candidate. **Do not open it while rating.**

For a repeatable set of specific photos:

```bash
python make_sheets.py --run runs/2026-12-01_run-1 --photos-file stems.txt
```

Open each sheet and fill `ratings.csv`. The default columns are:

```text
id,pass,tags,notes
R001,1,,
R002,0,soil_leak,
R003,0,lost_diseased,
```

Use `pass=1` for a usable canopy mask and `pass=0` otherwise.

Tags can be a semicolon-separated combination:

- `soil_leak`: canopy mask includes bare soil.
- `lost_diseased`: annotated diseased tissue is missing.
- `shadow_gap`: real canopy gaps or shadows are excluded incorrectly.
- `weed`: weeds are included in the canopy mask.

Notes are for the reason for a pass/fail decision. After rating, open `key.csv` to determine which candidate each random ID represents.

### Step 6: Apply the decision gates

```bash
python summarize.py --run runs/2026-12-01_run-1
```

The script reads `boxes.csv`, `photos.csv`, and any completed visual ratings, then prints each candidate's gate status.

The proposed gates in `GATES` are:

- **G1**: at least 95% of valid/test annotation boxes have coverage >= 0.40.
- **G2**: an index candidate is within 5 percentage points of the teacher on photos the teacher covers.
- **G3**: at least 80% of blind overlay ratings pass, with lost-diseased tissue in no more than 5%.
- **G4**: soil leakage appears in no more than 10% of blind ratings.

Edit `GATES` at the top of `summarize.py` only after the team agrees on the acceptance criterion.

For an experiment where the mask is intended to be a region of interest rather than a final canopy segmentation, use:

```bash
python summarize.py --run runs/2026-12-01_run-1 --roi
```

ROI mode ignores the box-coverage gate and uses only visual pass/rate gates G3/G4.

## 5. How Metrics Work

For an annotation box, coverage is:

```text
coverage = area of (box and mask) / area of box
```

A value of `1.0` means the mask covers the entire box. A value of `0.0` means the box and mask do not overlap.

In `boxes.csv`, `cov_<candidate>` is this coverage. `summary.csv` reports:

- Median coverage.
- The fraction of boxes with coverage >= 0.40.
- Coverage at thresholds from 0.1 through 0.9.

Coverage is reported for three groups:

- `dev(train)`: only train-split photos; use this for tuning.
- `report(valid+test)`: held-out result; use this for the experiment gate.
- `all`: a combined descriptive result, not a tuning target.

Do not tune thresholds on valid/test and then report the same photos as independent evidence.

## 6. Result Interpretation

The output verdicts are:

- `PASS`: the candidate meets all applicable gates.
- `FAIL`: the candidate misses at least one gate.
- `PENDING`: not enough evidence exists, usually because blind ratings or a teacher mask are missing.

A typical decision is:

- **An index candidate passes everything:** use it as the simpler prototype path; ZeroPlantSeg distillation is optional.
- **Only the teacher passes:** keep a teacher run in scope and improve or extend the cheap-mask candidate later.
- **No candidate passes:** reconsider the mask method, inputs, or acceptance gates.

The quality of a mask cannot be inferred from annotation coverage alone. Always inspect `canopy_stats.py` and the blind visual sheets.

## 7. Files in This Folder

- `common.py`: shared path defaults, COCO/manifest loading, image resizing, and run-folder creation.
- `candidates.py`: ExG/VARI formulas, thresholds, shadow exclusion, and morphology cleanup.
- `inspect_inputs.py`: verifies dataset and ZeroPlantSeg input/output structure.
- `run_probe.py`: creates candidate masks and numeric coverage tables.
- `sweep_threshold.py`: compares fixed index thresholds on the train split.
- `canopy_stats.py`: checks canopy fractions and detects whole-image or excessive masks.
- `make_sheets.py`: creates blinded visual overlay sheets and rating templates.
- `failure_crops.py`: creates crops around the weakest ground-truth boxes.
- `summarize.py`: applies E1 gate values and prints final verdicts.
- `stems.txt`: a reusable set of photo stems for focused sheet generation.
- `runs/`: generated experiments, masks, ratings, and result CSVs.

The source scripts and `runs/` folders are intentionally separate. Source scripts define reproducible operations; a run folder records the parameters and outputs for one attempt.

## 8. Example Complete Run

```bash
cd <PlantSeg root>/experiments/e1_mask_selection

# 1. Verify the dataset and local paths.
python inspect_inputs.py

# 2. Generate the candidate masks and numeric metrics.
python run_probe.py --candidates exg@0.06 exg@0.06~sh0.45 exg@0.06~sh0.60

# 3. Sweep thresholds using the train split for tuning.
python sweep_threshold.py --index exg

# 4. Create blind visual sheets.
python make_sheets.py --run <printed run folder> --sample 12 --seed 0

# 5. Fill ratings.csv, then inspect key.csv.

# 6. Check canopy leakage and failed annotation crops.
python canopy_stats.py --run <printed run folder>
python failure_crops.py --run <printed run folder> --candidate exg_t0.06 --n 24

# 7. Print the PASS/FAIL/PENDING summary.
python summarize.py --run <printed run folder>
```

## 9. Known Limitations

- Index thresholds and morphology values are starting points, not validated plant-science constants.
- Real photos can contain feathery canopy, glare, dry tissue, weeds, strong shadows, and sparse rows.
- A high ground-truth coverage score does not catch soil leakage.
- The provided blind-rating process is a small judgment sample, not a statistical significance test.
- Masks are evaluated at `--work-long-side` (default 1536 pixels). Coordinates are scaled to match that working resolution.
- A missing precomputed teacher mask is recorded as no value for that photo rather than being invented or filled.