# E3 - yellowing / hue-deviation color channel

Built on your `canopy_discoloration.py` prototype. Install at `<PlantSeg root>/experiments/e3_color_channel/`, next to
`e1_mask_selection/` (it imports E1's `common.py` and `candidates.py`). CPU-only (OpenCV + NumPy).

## What the channel does
1. ROI = E1 mask: ExG > 0.06 with shadow exclusion at 0.45 x median vegetation L*; photos with ROI < 3% are skipped.
2. Valid pixels = ROI, minus glare, minus low-chroma / out-of-band hue, minus excluded boxes.
3. Smooth the a*-b* vector (Gaussian, valid pixels only) at scale `sigma`, convert to hue angle.
4. Relative mode: z = (photo median hue - local hue) / robust spread; flag z > `z`, hue shift > `min-dev` degrees.
   Absolute mode (`--abs-angle`): flag smoothed hue below a fixed angle (needs per-device calibration).
5. Regions with mean hue >= 75 deg are 'yellowing'; below that 'browning' (the detector's job, reported separately).
Working size is set by the SHORT image side (default 1000 px), never upscaled. The pale branch is not ported.

## Run order
1. `python e3_samples.py <healthy.png> <unhealthy.png>` - sanity check against your prototype's outputs.
2. `python e3_calibrate.py` - false alarms on zero-box photos (edge bands excluded) over sigma x z, per device group,
   plus a review sheet of the most-flagged photos. LOOK AT THE SHEET: flags on 'healthy' photos may be real.
3. `python e3_synthetic.py [--quick]` - detection limits for synthetic yellow patches (size x hue shift x sigma);
   read together with step 2. This is a positive control, not real yellowing.
4. `python e3_ring.py` - does the score rise just outside labeled necrosis boxes (weak halo check)?

## Caveats
- `--min-area-frac` (default 0.0005 of the working image, ~660 px) is a hard floor on region size: patches or halos smaller than that can never be detected. Set it from the real halo size once known.
- Thresholds (z, min-dev, brown angle 75 deg, sigma) are unvalidated starting points.
- Relative scoring cannot see photo-wide yellowing (the baseline moves with it); absolute mode needs per-device calibration.
- The `IMGnnnnnnnn|4160x1872` group likely mixes devices; `e3_calibrate.py` prints per-group hue/lightness spread to check.
- Records carry no confidence; `deviation_score` is a z-score, not a probability.