# E3: Color-Channel Discoloration Detection

E3 tests whether Lab color information can find yellowing or browning around diseased plant tissue.

This experiment builds on the canopy mask work in `e1_mask_selection/`. It is a CPU-only prototype that converts canopy pixels to a hue angle, compares each region with the rest of the photo, and produces likely discoloration regions.

## 1. Read This First

### The problem

A necrosis or disease label may only cover the damaged center of a lesion. The tissue immediately surrounding that center can be yellow, brown, or otherwise color-shifted even where no bounding box exists.

E3 asks whether a statistical color signal can detect that halo inside the canopy.

The method is not a disease classifier. It reports connected regions that are unusually different in color from the photo's own canopy baseline.

### What E3 produces

For a photo, E3 can produce:

- A canopy **region of interest** (ROI) from ExG.
- A valid-pixel mask that removes glare, shadows, low-chroma pixels, and optionally labeled boxes.
- A smoothed hue map.
- A deviation score for each pixel.
- Connected region records classified as:
  - `yellowing`
  - `browning`
- An overlay image and an inferno heatmap.
- A JSON record for each detected region.

A `deviation_score` is a z-score or degree-based score, not a probability. It does not represent confidence.

### Relative versus absolute mode

The default **relative mode** compares local hue with the photo median:

```text
deviation score = (photo median hue - local smoothed hue) / robust hue spread
```

Positive values indicate a yellow-ward shift. Relative mode cannot detect a color shift that is present across the entire photo because the entire photo moves the baseline.

**Absolute mode** is enabled with `--abs-angle`. It compares smoothed hue against a fixed angle instead of a photo baseline. It requires calibration by camera or capture device.

## 2. Location and Dependencies

E3 imports shared E1 code directly:

- `experiments/e1_mask_selection/common.py`
- `experiments/e1_mask_selection/candidates.py`

Run E3 with the PlantSeg repository and `experiments/` directory available on `PYTHONPATH`. From the PlantSeg root:

```bash
cd <PlantSeg root>
export PYTHONPATH="$PWD:$PWD/experiments"
python experiments/e3_color_channel/e3_samples.py \
  experiments/e3_color_channel/samples_in/healthy.png \
  experiments/e3_color_channel/samples_in/unhealthy.png
```

E3 requires:

- Python 3.10-3.12
- NumPy
- OpenCV

For a minimal environment:

```bash
python -m pip install numpy opencv-python
```

The full ZeroPlantSeg environment is not required for E3's image-only scripts.

The default COCO, manifest, and image paths are inherited from E1's `common.py`. They assume:

- `split_manifest_1.csv`
- `training/source/result.json`
- `training/source/images/`

under `<PlantSeg root>/../../Pictures/`. Override these paths with the `--manifest`, `--coco`, and `--images` flags where available.

## 3. How the Algorithm Works

E3 processes one photo through these stages:

1. **Resize**

   The shorter image side is scaled to a working size of 1000 pixels by default. E3 never enlarges an image; it only downscales.

2. **Create an ExG ROI**

   The default ROI is ExG > 0.06, with shadow exclusion at 45% of median vegetation lightness.

   Photos with less than 3% canopy ROI are skipped.

3. **Remove invalid pixels**

   E3 removes:

   - Pixels brighter than `glare_l=235` with low chroma.
   - Low-chroma pixels.
   - Hue values outside the configured angle band.
   - Optional ground-truth boxes or a caller-provided exclusion mask.

4. **Smooth hue correctly**

   E3 smooths the Lab `a*` and `b*` vectors with a Gaussian filter, then converts the smoothed vector to a hue angle.

   This avoids directly averaging circular hue angles, because 175 degrees and 30 degrees should not be averaged through 102 degrees.

5. **Calculate deviation**

   The result is either relative z-score deviation or absolute deviation from a fixed angle.

6. **Extract regions**

   Pixels are thresholded, opened and closed, and converted to connected regions.

   Each region must be at least `min_area_frac` of the working image. The default is 0.0005, or roughly 660 pixels in a 1000 x 1330 working image.

   Regions with mean hue >= 75 degrees are reported as yellowing. Regions below 75 degrees are reported as browning.

## 4. Recommended Workflow

### Step 1: Run a sample sanity check

```bash
python experiments/e3_color_channel/e3_samples.py \
  experiments/e3_color_channel/samples_in/healthy.png \
  experiments/e3_color_channel/samples_in/unhealthy.png
```

The default output directory is `samples_out/`.

For each photo, this writes:

- `<stem>_e3.png`: side-by-side overlay and hue-deviation heatmap.
- `<stem>_records.json`: parameters and detected region records.

Useful arguments include:

```bash
python experiments/e3_color_channel/e3_samples.py path/to/photo.jpg \
  --out-dir output/test \
  --sigma 6 \
  --z 2.5 \
  --min-dev 3 \
  --exg-thr 0.06 \
  --roi-shadow-frac 0.45
```

The overlay uses:

- Red contours for yellowing regions.
- Orange contours for browning regions.
- Blue tint for excluded deep shadow.

### Step 2: Calibrate false alarms

Run E3 on all photos with no annotation boxes:

```bash
python experiments/e3_color_channel/e3_calibrate.py
```

These zero-box photos are treated as presumed healthy. This is only an upper bound on false alarms: the review sheet may reveal real but unlabeled discoloration.

The script searches a grid of:

- Smoothing values: `--sigmas 3 6 12 24`
- Z thresholds: `--zs 2 2.5 3 4`

Top and bottom edge bands are excluded by default to avoid necrosis that may occur there.

Outputs:

- `calibration.csv`: every photo, sigma, z threshold, and region count.
- `device_stats.csv`: baseline hue, hue spread, lightness, chroma, ROI fraction, and shadow fraction.
- `false_alarm_summary.csv`: false-alarm rate by camera/device proxy and threshold.
- `review_flagged.jpg`: visual review of the most flagged zero-box photos.

Example tuning run:

```bash
python experiments/e3_color_channel/e3_calibrate.py \
  --sigmas 3 6 12 \
  --zs 2.5 3.0 4.0 \
  --review-sigma 6 \
  --review-z 3.0 \
  --review-n 12
```

Use the per-device statistics to determine whether a device proxy actually represents multiple cameras or capture conditions. Wide hue ranges or strongly separate lightness distributions suggest that a fixed absolute threshold is unsafe.

### Step 3: Measure synthetic detection limits

```bash
python experiments/e3_color_channel/e3_synthetic.py --quick
```

This is a positive control, not evidence of real plant discoloration. It takes healthy photos, inserts soft yellow-ward hue patches, and asks whether E3 detects a chosen fraction of the patch.

The full grid uses:

- Patch diameters: `12`, `24`, `48`, `96` working pixels.
- Hue shifts: `5`, `10`, `15`, `25` degrees.
- Sigma values: `3`, `6`, `12`, `24`.
- Z thresholds: `2.5`, `3.0`.

The default command can be run as:

```bash
python experiments/e3_color_channel/e3_synthetic.py
```

The script writes `synthetic.csv` and prints a detection table. Read it together with the false-alarm table from `e3_calibrate.py`.

For example, a threshold that reaches 80% detection with a 10-degree shift may still be unacceptable if healthy photos trigger frequently at that threshold.

The `shift=0` column is the chance baseline.

### Step 4: Test halos around necrosis boxes

```bash
python experiments/e3_color_channel/e3_ring.py
```

This test checks whether the score is higher just outside labeled necrosis boxes than in canopy far from all boxes.

It:

- Excludes all ground-truth boxes from baseline calculation, smoothing, and detection.
- Defines a ring outside each box.
- Defines canopy farther than twice the ring margin as a control.
- Reports median ring/control z-scores and yellow-pixel fractions.

The output is `ring.csv`.

The ring test is weak evidence:

- It cannot reveal halos hidden inside a box.
- A ring box can include unrelated tissue or soil.
- Only valid labeled boxes with enough ring/control pixels are included.

Use it as a hypothesis check, not as proof that E3 detects yellowing.

## 5. Important Parameters

The default parameters are in `Params` in `color_channel.py`:

| Parameter | Default | Meaning |
|---|---:|---|
| `short_side` | 1000 | Working resolution of the shorter image side |
| `exg_thr` | 0.06 | ExG threshold used to create the ROI |
| `roi_shadow_frac` | 0.45 | Removes pixels darker than this fraction of median vegetation lightness |
| `min_roi_frac` | 0.03 | Photos below this canopy fraction are skipped |
| `glare_l` | 235 | Lightness considered possible glare |
| `min_chroma` | 12 | Minimum Lab chroma required for a valid pixel |
| `sigma` | 6 | Gaussian smoothing scale in working pixels |
| `spread_floor` | 0.5 | Prevents unstable z-scores in very uniform photos |
| `z_thresh` | 2.5 | Relative deviation threshold |
| `min_dev_deg` | 3 | Minimum hue shift in degrees |
| `min_area_frac` | 0.0005 | Minimum connected-region area |
| `brown_angle` | 75 | Mean hue below this is browning; above is yellowing |

`--min-area-frac` is a hard floor. Patches or halos smaller than this fraction can never be reported.

## 6. Reading the Output Files

### `calibration.csv`

Each row contains one photo, sigma, z threshold, and the number of yellow and brown regions found.

Look for:

- The fraction of presumed-healthy photos flagged.
- Whether flags cluster at particular sigma/z combinations.
- Large region counts that may indicate global photo shifts rather than isolated lesions.

### `device_stats.csv`

Each row summarizes one photo's baseline hue, robust hue spread, median lightness, median chroma, ROI fraction, and shadow fraction.

This is the main evidence for whether relative or absolute scoring is appropriate.

### `false_alarm_summary.csv`

Each row summarizes one device proxy, sigma, and z threshold:

- `share_photos_flagged`: percentage of presumed-healthy photos with at least one yellowing region.
- `median_regions` and `p90_regions`: region count distribution.
- `median_area_pct_roi` and `p90_area_pct_roi`: reported region area distribution.

`n_photos` should be checked before interpreting these rates. A single photo is not a useful calibration sample.

### `synthetic.csv`

Each row contains a patch placement and whether the region overlap passed the configured hit threshold.

Use it to see the smallest and weakest synthetic shift the chosen settings reliably detect.

### `ring.csv`

Each row compares a ring around one labeled box with far-away canopy at a chosen sigma:

- `ring_z` and `ctrl_z`: mean deviation scores.
- `delta_z`: ring minus control.
- `ring_yellow_frac` and `ctrl_yellow_frac`: fraction of pixels classified as yellowing.

## 7. JSON Region Schema

`e3_samples.py` writes records with fields such as:

```json
{
  "photo": "unhealthy",
  "class_name": "color_yellowing",
  "source": "color_stat",
  "bbox_xyxy": [4498, 3170, 4841, 3491],
  "area_px": 55976,
  "area_pct_of_roi": 0.2384,
  "deviation_score": 2.931,
  "peak_score": 3.764,
  "mean_hue_deg": 96.09,
  "sigma": 6.0,
  "z_thresh": 2.5
}
```

Use `class_name=color_browning` for browning regions. Both region types are currently diagnostic findings, not a model-confidence output.

## 8. Files in This Folder

- `color_channel.py`: core Lab color scoring, mask creation, smoothing, region extraction, and rendering.
- `e3_samples.py`: runs E3 on named image files and writes overlays and JSON records.
- `e3_calibrate.py`: estimates false alarms on zero-box photos and compares device groups.
- `e3_synthetic.py`: applies artificial hue patches to healthy photos for a positive-control test.
- `e3_ring.py`: tests score differences around labeled necrosis boxes.
- `samples_in/`: sample healthy and unhealthy input images.
- `samples_out/`: generated overlays and JSON records.
- `runs/`: calibration, synthetic, and halo-ring run outputs.

## 9. Example Complete Run

```bash
cd <PlantSeg root>
export PYTHONPATH="$PWD:$PWD/experiments"

# 1. Run a simple sample check.
python experiments/e3_color_channel/e3_samples.py \
  experiments/e3_color_channel/samples_in/healthy.png \
  experiments/e3_color_channel/samples_in/unhealthy.png

# 2. Measure false alarms on presumed-healthy photos.
python experiments/e3_color_channel/e3_calibrate.py --review-n 12

# 3. Inspect synthetic detection limits.
python experiments/e3_color_channel/e3_synthetic.py --quick

# 4. Test halos around labeled necrosis.
python experiments/e3_color_channel/e3_ring.py
```

Inspect `review_flagged.jpg`, `synthetic.csv`, and `ring.csv` together before choosing final thresholds.

## 10. Known Limitations

- The default thresholds are starting points, not biologically calibrated constants.
- Relative scoring moves with whole-photo yellowing and cannot identify photo-wide shifts.
- Absolute hue thresholds require per-camera or per-device calibration.
- Zero-box photos are only a surrogate for healthy data.
- Small halos below `min_area_frac` are never returned.
- The browning/yellowing split at 75 degrees is not biologically validated.
- Device-name proxies can merge multiple devices or capture conditions.
- Region scores are z-scores or degree deviations, not probabilities.