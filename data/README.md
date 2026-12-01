# Released results (`data/`)

Per-image results and summaries of the crop benchmark. Images and model weights are not included; everything here can
be regenerated with `wmbench/` (see the main README), and the summaries can be rebuilt from the per-image files with
the scripts in `analysis/`.

**Methods (11).** Post-hoc, 500 COCO val2017 images: `dwtdct`, `hidden`, `mbrs`, `cin`, `trustmark`, `wam`
(community TorchScript exports), `videoseal`, `pixelseal`. In-generation, 300 Stable Diffusion 2.1 pairs (watermarked
and unwatermarked image from the same prompt and seed): `treering`, `gaussian_shading`, `guidance_vs`.

**Conventions.**
- Edit chains are written as `name(param=value,...)`; `A>B` applies A, then B. `family` groups the chains (the edit
  name, or `composite` for combinations).
- TPR@1% (`tpr@0.01`) and TPR@0.1% (`tpr@0.001`) use thresholds set on clean, unwatermarked images
  (`joint_benchmark/thresholds.csv`). A detection counts when the score exceeds the threshold (`score > thr`).
  The original input-handling summaries counted `score >= thr`; their `_gt` versions use `>`. The two rules differ
  only for DWT-DCT, whose scores come in steps of 1/48.
- Bit accuracy is the fraction of correctly decoded message bits (Tree-Ring carries no message). An image the detector
  cannot read (only DWT-DCT, for inputs smaller than 256 x 256) counts as a miss with bit accuracy 0.5.
- Per-image files have the columns `method, [policy,] image_id, is_wm, attack, family, bit_acc, score, ms`
  (`is_wm` = 1 for watermarked images, 0 for clean negatives; `ms` = detection time).

## `joint_benchmark/` - the 149 edit chains

Post-hoc methods: 149 chains on 500 images. In-generation methods: 149 chains on 300 pairs, except Tree-Ring and
Gaussian Shading, which lack the two masked crops filled with the unwatermarked original at keep 0.25 and 0.75 (147).

| File | Contents |
|---|---|
| `summary.csv` | one row per (method, chain): `n`, `bit_acc`, extraction-failure rate, TPR@1% and TPR@0.1%, bootstrap 95% interval of TPR@1% (`tpr_lo`, `tpr_hi`), false-positive rate of edited negatives |
| `thresholds.csv` | thresholds at 1% and 0.1% FPR. Post-hoc: 3,872 COCO negatives. In-generation: the stricter of 300 same-seed negatives and the 3,872 COCO negatives (`n_neg`, `n_pool`, `measurable`) |
| `tolerances.csv` | the point where TPR@1% first falls below 50%, linearly interpolated: shift `T50_px` (also as % of the width and in detector pixels), zoom `Z50`, cut-crop area `K50_*`, border ratio `P50_*`, black-masked area `C50_black_mask_area`; `inf` / `0` when the curve never crosses |
| `table3_rows.csv` | per-method means over all chains (`full_*`) and over the 147 chains all methods share (`c147_*`) |
| `curve_*.csv` | single-factor response curves, TPR@1% per method: diagonal shift, zoom, cut crop (center / random position), one-side trim, borders by fill (`pad_0`, `pad_255`, `pad_blur`, `pad_donor`), black masked crop, masked crops by fill at keep 0.25 / 0.5 / 0.75 |
| `realistic.csv` | TPR@1% of the 41 framing edits (aspect crops, stories, screenshots, collages, patch inserts, pasting, padding after a cut, trimming, and their JPEG-80 combinations) |
| `rank_correlations_11methods.csv` | Kendall tau-b between the family means of masked crops, cut crops, borders and shifts (method bootstrap with 4,000 resamples, leave-one-out range; TPR and bit accuracy) |
| `rank_correlations_9methods.csv` | the same for the 9 methods without Tree-Ring and Gaussian Shading |
| `tau_checks.csv` | checks of the rank comparison: paired differences, borders split by fill, subsets with 1-3 methods removed, framing edits as an external reference, natural fills, patch inserts as an occlusion control, rotation and non-geometric distortions |
| `shape_by_method.csv` | TPR@1% for the same retained area cut as a square or as a 1:2 / 2:1 strip, 11 methods |
| `t50_direction.csv`, `curve_shift_one_axis.csv` | T50 for diagonal shifts and for shifts along one axis only; the one-axis curves |
| `summary_p1_extras_generative.csv` | Tree-Ring, Gaussian Shading and Guidance-VS rows for the strips and one-axis shifts (kept out of `summary.csv`) |
| `pvalue_calibration.csv` | clean negatives against the binomial model: bit-accuracy spread and the FPR of binomial thresholds |
| `attacked_neg_fpr.csv` | false-positive rate of edited negatives at the clean 1% threshold |

## `exp_d_preprocess/` - input handling before the detector

8 post-hoc methods, 25 chains, 150 watermarked and 150 clean images per method (DWT-DCT 60 + 60). Only the processing
in front of the detector's own resize changes.

| File | Contents |
|---|---|
| `raw/<method>.csv` | per-image results for the policies `resize` (fed as is), `pad_tl`, `pad_center`, `autotrim`, `oracle_realign` |
| `preprocess_summary.csv` | the original aggregate with thresholds from the 150 negatives of each run |
| `preprocess_calibrated_summary.csv` | per (method, policy, chain) at the pooled thresholds of `joint_benchmark/thresholds.csv` (`score >= thr`) |
| `raw_reg/<method>.csv`, `raw_reg/<method>_reglog.csv` | policy `register_sift`: each edited image is registered to its unwatermarked original (SIFT, Lowe ratio 0.75, RANSAC similarity transform, 3 px, at least 10 inliers) and warped onto a zero-filled canvas. The log has keypoints, matches, inliers, the error against the true transform (mean and max over a 5 x 5 grid on the kept content), scale and rotation |
| `registration_calibrated_summary.csv`, `registration_error_summary.csv` | registration results at the pooled thresholds; success rate and error per chain |
| `raw_reg_hard/` | registration under harder conditions: a 50% random crop followed by JPEG 80, JPEG 50, half downscaling, or downscaling + JPEG 80. `<method>.csv` holds the inputs fed as is, `reg_<method>.csv` and `<method>_reglog.csv` the registered ones; summary in `registration_hard_summary.csv` |
| `raw_sync/<method>.csv`, `_synclog.csv`, `_quality.csv` | SyncSeal: the watermarked images also carry the synchronization watermark. Policies `sync_none` (as is), `sync_unwarp` (released unwarp with the predicted corners), `sync_fine` (same prediction, one warp without rounding), `sync_oracle` (true position). The log has the predicted corners and the position error; the quality file the PSNR of the added watermark |
| `sync_calibrated_summary.csv`, `sync_regions.csv`, `sync_crop50_random_by_method.csv`, `sync_all25_by_method.csv`, `sync_error_summary.csv`, `sync_quality.csv` | SyncSeal summaries: per cell, by frame type next to the other policies, per method, position error, image quality |
| `*_gt.csv` | the three calibrated summaries recomputed with `score > thr` |

## `shape_crop/` - shapes and directions

| File | Contents |
|---|---|
| `raw/<method>.csv`, `shape_summary.csv` | same-area strips on the 500 watermarked images of the 8 post-hoc methods: keep 0.5 / 0.25, aspect 1:2 / 2:1, center / random position (watermarked images only; thresholds from `joint_benchmark/thresholds.csv`) |
| `raw_dirshift/<method>.csv` | shifts along one axis only, 1-64 px, 14 chains |
| `rollcheck/<method>.csv` | circular (wrap-around) shifts at 3 and 4 px for CIN and MBRS |

## `exp_i_convnext_probe/` - GRN probe

| File | Contents |
|---|---|
| `arch_info.json` | decoder architectures and the hooked layers of PixelSeal, VideoSeal and WAM |
| `probe_raw.csv` | per image: bit accuracy pooled over the whole image or only the kept region, spatial alignment, decoder and GRN response norms (3 methods x 16 fill/border chains x 50 images) |
| `probe_summary.csv` | means per method and chain |

## `baseline_and_repro/` - stage 1 and implementation checks

| File | Contents |
|---|---|
| `paper_check.csv` | each method re-run under its own paper's evaluation protocol, next to the reported number |
| `quality.csv` | PSNR and SSIM of watermarked against clean images (500 post-hoc images, 100 in-generation pairs) |
| `crop_definitions.csv` | bit accuracy of the cut crop, the masked crop and a crop resized back, at keep 0.75 / 0.5 / 0.25 |
| `guidance_vs_repro_v1.csv`, `guidance_vs_repro_v2.csv` | Guidance-VS against post-hoc VideoSeal on 8 prompts, reading "crop 50%" as 50% of the area (v1) or as a side ratio of 0.5 (v2) |
| `summary.csv`, `bit_acc.csv`, `tpr.csv` | stage-1 sweeps of classical distortions (JPEG, resize, crops, patch insert, pasting, blur, noise, salt-and-pepper, brightness, contrast, rotation) and their ordered combinations |
| `order_effects.csv` | bit accuracy of A then B against B then A |

## `literature_audit/`

`crop_audit.csv` describes how 26 watermarking papers evaluate cropping: whether they evaluate it, the operator, the
size unit and whether it is consistent within the paper and with the public code, the fill, whether the crop keeps
pixel alignment (masked) or not (cut), the source checked, and notes.
