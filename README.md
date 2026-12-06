# CS5330: Spatially Adaptive Image Dehazing

A Dark Channel Prior (DCP) baseline plus local-feature blending of the original
and dehazed image, with a paired-image evaluation on NH-HAZE, O-HAZE, and RESIDE.

**Status:** final evaluation done with a validation/test split
([Final evaluation](#final-evaluation-validationtest-split)). On the real-haze
test images the adaptive weight map is within 0.1 dB of a single blend weight.
The blue-tint correction adds 0.5 to 1.1 dB, but it helps the single-weight
blend just as much, so the gain comes from the color fix, not from adaptivity.
A weight map learned from the same kind of features on the validation images
([Learned weight map](#learned-weight-map)) adds about 1 dB on the real-haze
test images, and here the gain does come from varying the weight across the
image. On the held-out RESIDE set the hand-made map, the learned map and the
blue correction all do worse than a single blend weight, because none of them
can tell sky from haze.

## Quick start (including VS Code)

Open this folder in VS Code with **File → Open Folder**, then open its terminal.
Python 3.10+ is recommended. No GPU is required.
The prototype was checked on macOS with Python 3.13, NumPy 2.5.4, and OpenCV
4.14.0.94. `requirements-lock.txt` records that exact dependency pair;
`requirements.txt` allows compatible versions.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python demo.py
python -m unittest -v
```

On Windows, activate with `.venv\Scripts\activate` instead.
In VS Code, use **Python: Select Interpreter** to select `.venv`.

Process an image you have permission to use:

```bash
python dehaze.py data/hazy.jpg --output results/example
```

Run the paired-image evaluation (needs the extra packages in `requirements.txt`):

```bash
python evaluate_dehazing.py   # NH-HAZE + O-HAZE; settings are constants at the top of the file
python evaluate_heldout.py    # RESIDE, tables only, about 5 minutes on a laptop CPU
python final_evaluation.py    # final numbers with the validation/test split, about 15 minutes
python make_figures.py        # success/failure figures in figures/, after final_evaluation.py
python tmin_sweep.py          # t_min 0.05 to 0.5 on all four sets, about 10 minutes
python learned_weight.py      # learned weight map, after final_evaluation.py, about 10 minutes
python make_weight_figure.py  # hand-made vs learned vs oracle weight maps
```

Each run saves `original.png`, `dcp.png`, `fixed.png`, `adaptive.png`,
`weights.png`, `raw_weights.png`, `transmission.png`, the four feature maps,
`comparison.png`, and `run.json` with parameters. Images are processed at their
original resolution; large images can take more memory.

## Pipeline

1. Compute the dark channel using a local minimum over RGB channels and a 15×15 window.
2. Select atmospheric light from the brightest RGB pixel among the top 0.1% dark-channel pixels.
3. Estimate transmission with omega=0.95 (`dehaze.py` default; every run in
   `evaluation_results/` uses omega=0.90), refine with a grayscale guided filter,
   and recover the DCP image with transmission floored at 0.1.
4. Extract mean HSV value, mean saturation, luminance standard deviation, and
   mean Sobel gradient magnitude in densely overlapping windows.
5. Normalize contrast and gradient using fixed scales, then compute:

   `score = -0.5 + 1.5 * brightness - saturation - contrast - 0.5 * gradient`

   `weight_raw = sigmoid(score)`

6. Refine weights with the original grayscale image as guidance; clip to [0,1].
7. Blend: `adaptive = (1 - weight) * original + weight * dcp`.

The fixed baseline uses alpha=0.5 by default. Larger weights mean stronger use
of the DCP output. All calculations use float32 RGB in [0,1]. Guided filtering
uses radius=20 and epsilon=0.001 by default. This is a grayscale-guidance
implementation, not the full color guided filter.

## Example

![Synthetic pipeline comparison](examples/synthetic/comparison.png)

The image is generated procedurally by `demo.py`. The panels show original
synthetic haze, DCP, fixed blending, adaptive blending, weights, and estimated
transmission. Grayscale weights and transmission maps use black=0, white=1.
This checks that the pipeline runs; it is not a natural-image dataset result.

## Results

All numbers use the quarter-size images in `datasets/datasets_quarter_size`.
PSNR is in dB; higher PSNR and higher SSIM are better. Methods:

- `original`: the hazy input, no processing.
- `dcp`: the DCP output.
- `fixed`: blend with weight 0.5 everywhere.
- `matched_fixed`: blend with one weight per image, equal to the mean of that
  image's adaptive weight map. It uses the same total amount of DCP as
  `adaptive`, so `adaptive - matched_fixed` isolates the effect of varying the
  weight across the image.
- `adaptive`: blend with the per-pixel weight map.
- `tuned_fixed`: one weight for every pixel of every image, chosen on the
  validation images.

### Final evaluation (validation/test split)

Script: `final_evaluation.py`. Outputs: `evaluation_results/final/`
(`headline.csv`, `paired_differences.csv`, `summary_all_methods.csv`,
`per_image.csv`, `selection.json`, `config.json`).

Protocol:

- NH-HAZE and O-HAZE are split by scene into 79 validation and 20 test images
  (`splits/real_haze/`, made by `prepare_data.py` with seed 42).
- Two choices are made on the validation images only, by mean SSIM:
  the single blend weight for `tuned_fixed` (chosen: 0.8), and the weight-map
  coefficients (chosen: brightness 3.0, the `b3` set; the later
  brightness 5 / contrast -4 / gradient -2 set scored 0.6055 against 0.6058,
  effectively a tie).
- The test images and RESIDE are evaluated once with those choices.
  Nothing was chosen on RESIDE.
- `+blue` applies the blue-tint correction from `dehaze_with_blue_correction.py`
  (settings from `evaluate_dehazing_blue_adjustment.py`) to that method's output.
- CIEDE2000 is the mean color difference to the ground truth; lower is better.

Test images and RESIDE (PSNR dB / SSIM / CIEDE2000):

| Method | NH-HAZE test (11) | O-HAZE test (9) | RESIDE outdoor (492) | RESIDE indoor (50) |
|---|---|---|---|---|
| dcp | 13.27 / .504 / 22.2 | 16.65 / .670 / 17.3 | 18.35 / .890 / 9.07 | **19.54 / .808 / 7.91** |
| tuned_fixed (0.8) | 13.82 / .511 / 20.7 | 17.20 / .670 / 15.9 | 20.12 / **.904** / 7.41 | 17.78 / .780 / 9.48 |
| matched_fixed | 13.94 / .510 / 20.2 | 17.11 / .663 / 15.6 | **20.43** / .901 / **7.21** | 17.64 / .777 / 9.62 |
| adaptive | 14.02 / .506 / 20.1 | 17.15 / .660 / 15.6 | 18.94 / .876 / 8.40 | 17.25 / .762 / 10.14 |
| tuned_fixed+blue | 14.19 / **.518** / 18.8 | 18.18 / **.681** / 13.5 | 18.97 / .901 / 8.92 | 17.73 / .778 / 9.87 |
| matched_fixed+blue | 14.40 / .516 / 18.4 | 18.20 / .675 / 13.2 | 19.33 / .898 / 8.74 | 17.59 / .775 / 10.01 |
| adaptive+blue | **14.46** / .512 / **18.3** | **18.24** / .672 / **13.2** | 17.99 / .872 / 9.88 | 17.19 / .760 / 10.52 |

Paired differences (mean over images; win rate = share of images where the
first method has the higher PSNR), from `paired_differences.csv`:

| Comparison | NH-HAZE test | O-HAZE test | RESIDE outdoor |
|---|---|---|---|
| adaptive - matched_fixed, PSNR | +0.08 dB (73%) | +0.05 dB (56%) | -1.49 dB (0.6%) |
| adaptive - matched_fixed, SSIM | -0.004 | -0.003 | -0.025 |
| matched_fixed+blue - matched_fixed, PSNR | +0.46 dB (82%) | +1.09 dB (89%) | -1.10 dB (10%) |
| adaptive+blue - matched_fixed+blue, PSNR | +0.06 dB | +0.04 dB | -1.34 dB |

What this shows:

1. Spatial adaptivity: on real haze the weight map beats one weight per image
   by less than 0.1 dB PSNR and has slightly lower SSIM. On RESIDE outdoor it
   loses on 489 of 492 images.
2. Blue correction: it is the largest gain on real haze (+0.5 to +1.1 dB, lower
   color error), and the gain is the same whether it is added to the single
   weight or to the weight map. It is a color fix, independent of adaptivity.
3. Both fail on RESIDE outdoor for the same reason: they cannot tell sky from
   haze. The weight map gives sky the most DCP, and the blue correction removes
   blue from real blue sky (see the second row of the RESIDE figure below).
4. On RESIDE indoor, plain DCP is best and every blend loses to it.

The test sets are small (11 and 9 images), and some coefficient sweeps earlier
in the project used all 99 real-haze images, including the test scenes. The
validation/test numbers therefore still carry some optimism.

Figures (`make_figures.py`): for each set, the image where adaptive beats
matched_fixed by the most (top row) and by the least (bottom row).

![NH-HAZE](figures/nh-haze_outdoor_success_failure.jpg)
![O-HAZE](figures/o-haze_outdoor_success_failure.jpg)
![RESIDE outdoor](figures/reside_outdoor_success_failure.jpg)

### Learned weight map

Script: `learned_weight.py`. Outputs: `evaluation_results/learned_weight/`.

The hand-made score uses fixed coefficients. Here a model predicts the weight
from local features instead, and it is fitted to the oracle weight (the
least-squares blend weight computed from the ground truth) on training images.

- Features, all computed without the ground truth: brightness, saturation,
  contrast, gradient (as before), DCP transmission, dark channel, vertical
  position in the image, and the local size of the DCP change.
- Training data: the 79 real-haze validation images only. RESIDE is not used.
- Model choice: 5-fold cross-validation on the validation images, grouped by
  scene, by mean SSIM. Linear regression with pairwise products scored 0.6146,
  gradient-boosted trees 0.6148 (chosen; the two are effectively equal).
- The chosen model is refit on all 79 images and evaluated once on the test
  images and RESIDE. The tuned_fixed weight (0.8) and the hand-made `b3` map are
  the ones selected in the final evaluation above.

Cross-validation on the validation images (PSNR dB / SSIM):

| Method | NH-HAZE (43) | O-HAZE (36) |
|---|---|---|
| tuned_fixed | 13.34 / .509 | 17.55 / .732 |
| hand-made adaptive | 13.45 / .503 | 17.70 / .729 |
| learned | **14.12 / .513** | **18.52 / .737** |
| learned + blue | **14.91 / .523** | **19.82 / .748** |

Test images and RESIDE (PSNR dB / SSIM / CIEDE2000):

| Method | NH-HAZE test (11) | O-HAZE test (9) | RESIDE outdoor (492) | RESIDE indoor (50) |
|---|---|---|---|---|
| tuned_fixed | 13.82 / .511 / 20.7 | 17.20 / **.670** / 15.9 | **20.12 / .904 / 7.41** | 17.78 / .780 / 9.48 |
| hand-made adaptive | 14.02 / .506 / 20.1 | 17.15 / .660 / 15.6 | 18.94 / .876 / 8.40 | 17.25 / .762 / 10.14 |
| learned | 15.08 / .525 / 18.3 | 17.95 / .655 / 14.6 | 19.17 / .876 / 8.31 | 14.85 / .739 / 13.54 |
| matched_fixed of learned map | 13.92 / .504 / 20.0 | 16.75 / .640 / 15.4 | 20.38 / .891 / 7.31 | 15.50 / .745 / 12.86 |
| tuned_fixed + blue | 14.19 / .518 / 18.8 | 18.18 / **.681** / 13.5 | 18.97 / .901 / 8.92 | 17.73 / .778 / 9.87 |
| learned + blue | **15.69 / .533 / 16.3** | **19.24** / .669 / **12.1** | 18.37 / .871 / 9.80 | 14.86 / .737 / 13.90 |

Plain DCP remains best on RESIDE indoor (19.54 / .808 / 7.91).

Paired PSNR differences (win rate in brackets), from `paired_differences.csv`:

| Comparison | NH-HAZE test | O-HAZE test | RESIDE outdoor |
|---|---|---|---|
| learned - tuned_fixed | +1.26 dB (91%) | +0.75 dB (67%) | -0.95 dB (35%) |
| learned - hand-made adaptive | +1.06 dB (91%) | +0.79 dB (67%) | +0.23 dB (51%) |
| learned - matched_fixed of learned map | +1.16 dB (91%) | +1.20 dB (100%) | -1.21 dB (23%) |

What this shows:

1. On real haze the learned map gains about 1 dB over both the single weight
   and the hand-made map, and the comparison with its own matched_fixed shows
   the gain comes from where the weight is placed, not from how much DCP is
   used overall. This is the spatial gain the hand-made score could not reach.
   SSIM improves on NH-HAZE but is slightly lower than tuned_fixed on the
   O-HAZE test images.
2. On RESIDE the learned map still loses to a single weight. Trained on real
   haze only, it learns that bright, flat regions need DCP, and on RESIDE those
   regions are mostly sky (third row of the figure below). The failure has the
   same cause as before.
3. Most important features (permutation importance in `selection.json`):
   saturation, transmission, dark channel, brightness and vertical position.

![Weight maps](figures/weight_maps_hand_learned_oracle.jpg)

The test sets are small (11 and 9 images; the O-HAZE differences vary a lot
from image to image, standard deviation about 2 dB), so these gains should be
read as indicative.

### Transmission floor t_min

Script: `tmin_sweep.py`; results: `evaluation_results/tmin_sweep/summary.csv`.
With omega 0.90 the raw transmission is never below 0.1, so the default floor
t_min=0.1 is almost never reached (under 0.2% of pixels). Raising it changes
how strong DCP is, not where the weight map puts it:

| RESIDE outdoor | t_min 0.1 | 0.3 | 0.5 |
|---|---|---|---|
| DCP PSNR (dB) | 18.35 | 19.31 | 22.07 |
| adaptive - matched_fixed (dB) | -1.49 | -1.44 | -1.34 |
| correlation of weight map with oracle weight | -0.89 | -0.88 | -0.78 |

A higher t_min also lowers DCP PSNR on NH-HAZE and O-HAZE (13.15 to 12.99 dB
and 16.77 to 16.63 dB at 0.5). It does not fix the RESIDE failure.

### Earlier experiments: NH-HAZE (54 images) and O-HAZE (45 images), initial coefficients

Source: `evaluation_results/feature_ablation/baseline/method_comparison.csv`.

| Method | NH-HAZE PSNR | NH-HAZE SSIM | O-HAZE PSNR | O-HAZE SSIM |
|---|---|---|---|---|
| original | 11.63 | 0.430 | 13.80 | 0.605 |
| dcp | 13.15 | 0.508 | 16.79 | 0.708 |
| fixed | 13.24 | 0.491 | 17.11 | 0.698 |
| matched_fixed | 13.29 | 0.494 | 17.15 | 0.700 |
| adaptive | 13.36 | 0.490 | 17.16 | 0.697 |

Adaptive blending has the highest PSNR, but its margin over `matched_fixed` is
0.08 dB on NH-HAZE and 0.01 dB on O-HAZE, and its SSIM is lower than DCP on
both datasets.

### Feature ablation

Change in adaptive PSNR when one term is removed from the score
(`evaluation_results/feature_ablation/comparisons/changes_from_baseline.csv`):

| Removed term | NH-HAZE | O-HAZE |
|---|---|---|
| brightness | -0.61 | -1.18 |
| bias | +0.12 | +0.34 |
| saturation | +0.11 | +0.26 |
| contrast | +0.03 | +0.07 |
| gradient | +0.005 | +0.02 |

Brightness is the only term whose removal lowers PSNR. Removing any other term
raises PSNR slightly. Those terms are all negative, so removing one raises the
mean weight; `matched_fixed` rises by a similar amount in each case, which
points to the amount of DCP, not the spatial pattern, as the cause.

### Brightness coefficient and sigmoid strength

- Brightness coefficient 0 to 5 (`evaluation_results/brightness/comparison`):
  adaptive PSNR peaks at 3.0 (13.56 dB NH-HAZE, 17.60 dB O-HAZE). The mean
  weight rises from 0.30 to 0.87 over the sweep. `adaptive - matched_fixed`
  stays between -0.03 and +0.09 dB, and adaptive SSIM is below `matched_fixed`
  at every setting.
- Sigmoid strength k from 0.5 to 8 (`evaluation_results/sigmoid_strength/comparison`):
  a larger k makes the weight map vary more across the image. On NH-HAZE the
  adaptive margin grows to +0.13 dB at k=4. On O-HAZE it turns negative
  (-0.11 dB at k=4, -0.38 dB at k=8). SSIM falls on both datasets as k grows.
- Saturation coefficient (`evaluation_results/saturation`): graphs only; no
  summary table is committed yet.

### Held-out check on RESIDE

No setting was tuned on RESIDE. Source:
`evaluation_results/reside_heldout/*/method_comparison.csv`
(50 indoor and 492 outdoor images).

| Method | Indoor PSNR | Indoor SSIM | Outdoor PSNR | Outdoor SSIM |
|---|---|---|---|---|
| original | 9.54 | 0.612 | 15.94 | 0.813 |
| dcp | 19.54 | 0.808 | 18.35 | 0.890 |
| fixed | 14.21 | 0.727 | 20.54 | 0.888 |
| matched_fixed, brightness 1.5 | 15.12 | 0.741 | 20.57 | 0.890 |
| adaptive, brightness 1.5 | 14.96 | 0.732 | 19.34 | 0.873 |
| matched_fixed, brightness 3.0 | 17.64 | 0.777 | 20.42 | 0.901 |
| adaptive, brightness 3.0 | 17.25 | 0.762 | 18.94 | 0.876 |

The result from NH-HAZE and O-HAZE does not transfer. On RESIDE outdoor,
adaptive is 1.2 to 1.5 dB below `matched_fixed`. On RESIDE indoor, plain DCP is
best by a wide margin and every blend loses to it.

Why: the brightness term raises the weight in bright, flat regions. In
NH-HAZE and O-HAZE these are mostly dense haze, where DCP helps. In RESIDE
outdoor they are mostly sky, where DCP over-saturates, so the weight map is
close to the inverse of a ground-truth oracle weight (correlation -0.89).
Details, an exact decomposition of the PSNR gap, and example figures:
[analysis_reside/FINDINGS.md](analysis_reside/FINDINGS.md)
(`python analyze_reside_failure.py`, about 30 seconds).

## Known limitations

- The earlier coefficient sweeps (brightness, saturation, contrast, gradient,
  k, blue correction) were scored on all 99 NH-HAZE and O-HAZE images, test
  scenes included. Only `final_evaluation.py` uses the validation/test split.
- The real-haze test split is small (20 images), so differences under about
  0.2 dB are within image-to-image variation.
- Local brightness and low texture cannot separate dense haze from sky, which
  limits both the weight map and the blue correction.
- The saturation experiment committed about 3.8 GB of output images. The
  repository is slow to clone because of this.

## Next steps

- A sky cue that works for both real and synthetic haze. Position in the image
  is already a feature of the learned map, but trained on real haze alone it is
  not enough; real-haze training images with large sky regions would be needed.
- Export summary tables (CSV) for the saturation and blue-correction sweeps;
  only graphs are committed.

Brightness and low texture can reflect scene content rather than haze. The
weight map is a heuristic blending preference, not a calibrated haze estimate.
Blending can soften a bad DCP result but cannot recover details absent from both
inputs.

## References

- He, Sun, Tang. *Single Image Haze Removal Using Dark Channel Prior*, CVPR 2009.
  [Author project page](https://people.csail.mit.edu/kaiming/cvpr09/)
- He, Sun, Tang. *Guided Image Filtering*, ECCV 2010.
  [Author paper](https://kaiminghe.github.io/publications/eccv10guidedfilter.pdf)

The Python implementation in this repository was written for this prototype
with AI assistance. The algorithms above are attributed to their original authors.
