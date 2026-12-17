# Stage 3 pre-registration: Method B, Shapley attribution on top of ATC

Written 17 Dec 2026, before any Stage 3 code existed and before any Shapley value
was computed. It is committed on its own; the commit that adds
`src/stage3_shapley.py` comes after it in the history.

**Status of the evidence: exploratory, not confirmatory.** The held-out set was
used once already, in week 10. The blind-spot types (jpeg_compression, pixelate,
glass blur) were identified by looking at it. So a prediction that Shapley fails
on them is not an independent test. The sampling unit for an attribution claim is
the corruption type, not the batch, and all 19 CIFAR-10-C types have been seen.
More images of the same types would give a fresh sample but not a fresh test. A
confirmatory test needs a perceptually dissimilar corruption set, CIFAR-10-C-bar
(Mintun et al., NeurIPS 2021), which Method A needs as well. Every number this
stage reports on the held-out set is exploratory, and every file that reports one
says so.

All drift values carry the K = 2000 images-per-severity override
(`DW_IMAGES_PER_SEVERITY`). Sampling error is about one percentage point of
accuracy.

## 1. What is being tested

ATC (Garg et al., ICLR 2022) predicts the size of the accuracy drop well (held-out
Spearman 0.988) but names no factor. Week 10 named the factor as
argmax_j(w_j * d_j), with the frozen NNLS weights w and the per-feature drift d.
Because NNLS kept only three of six KS weights, that rule can only ever name noise,
colourfulness or edge density. On the held-out set it named noise or
colourfulness for all 60 batches, and noise for all three blur types.

Method B keeps ATC for the magnitude and replaces the attribution with Shapley
values over the six features. A Shapley value credits each feature with its
average marginal contribution over every coalition (subset) of the other
features. When two features are correlated, the credit is shared between them
instead of going to whichever one the full fit happened to keep. That sharing is
the property that might fix the week 10 failure.

## 2. What was already known when this was written

This pre-registration is not blind. Known in advance:

- the week 10 held-out results, including the week 10 rule's named feature for
  every held-out batch. For KS: noise 35, colourfulness 25. By type, shot_noise
  gets noise at s1-s2 and colourfulness at s3-s5, speckle_noise noise at s1 only,
  impulse_noise colourfulness at every severity, the three blurs noise at every
  severity, fog noise at s1-s4 and colourfulness at s5, and saturate
  colourfulness throughout. **The week 10 rule's score under the map in section 3
  is therefore known before evaluation: 8 of the 40 scorable held-out batches
  (KS).**
- for Wasserstein, only the counts of the week 10 rule (sharpness 55,
  colourfulness 5), not the per-batch breakdown;
- the per-feature drift values of every batch (`results/stage2_drift.csv`) and
  the frozen weights (`results/stage2_weights.json`);
- the week 11 diagnosis (`results/diagnosis_week11.log`), including the oracle
  weights fitted to the held-out drops. For KS these are sharpness 0.72 and
  brightness 0.27.

Not known: any Shapley value, any fit on a feature subset, and any attribution
other than week 10's.

## 3. Ground-truth attribution map

Each entry is derived from the corruption's definition in the generator that
produced CIFAR-10-C, `make_cifar_c.py` (Hendrycks & Dietterich, ICLR 2019;
github.com/hendrycks/robustness, `ImageNet-C/create_c/make_cifar_c.py`). The
definitions were read for this purpose. No drift value or accuracy figure was
used to decide an entry.

The six features (`src/features.py`) are all computed per image and summarised
over the image:

| feature | defined as |
|---|---|
| sharpness | variance of the Laplacian of the grey image |
| noise | mean absolute residual after a 3x3 Gaussian blur |
| brightness | mean grey level |
| contrast | standard deviation of the grey level |
| edge_density | fraction of pixels on a Canny edge |
| colourfulness | Hasler-Suesstrunk: spread and mean of the opponent channels rg, yb |

**Rule.** A feature is admissible for a corruption if it measures the property
that the corruption's defining operation is designed to change. A side effect is
not admissible. That covers a feature that responds only because an unrelated
change happens to move it, through clipping, through a colour-space round trip,
or because the feature responds to high frequencies regardless of their source.
The reason is what the output is for. The attributed factor is a message to an
operator about what happened to the data. Drift is unsigned: KS and Wasserstein
register a change in either direction. So "noise" named for a blurred image,
where the noise residual *falls*, would tell the operator that noise was
added, the opposite of what happened.

Three groups:

- **single**: one admissible feature;
- **set**: several features each measure the defining change;
- **none**: the defining operation is a local or spatial one (occlusion by an
  overlaid structure, geometric warping, block quantisation, resampling) that none
  of the six global, first-order statistics describes. Whatever those statistics
  register is a by-product. No answer is correct, so these batches are **not
  scored** as hits or misses. They are reported separately, because confidently
  naming a factor there is the failure mode that matters.

| corruption | split | group | admissible | definition (CIFAR parameters, s1 to s5) and reasoning |
|---|---|---|---|---|
| gaussian_noise | calibration | single | noise | `x + N(0, c)`, c = 0.04 to 0.10, independent per pixel and channel. Additive noise is what the noise residual measures. Laplacian variance, Canny edges and colourfulness (independent per-channel noise spreads the opponent channels) also rise. Those are side effects, excluded. |
| shot_noise | held-out | single | noise | `Poisson(x * c) / c`, c = 500 down to 50: signal-dependent photon noise, per channel. Same reasoning. |
| impulse_noise | held-out | single | noise | salt-and-pepper (`skimage random_noise`, mode `s&p`) on the RGB array, amount 0.01 to 0.07, so single channel values are set to 0 or 1. Same reasoning. The coloured outlier pixels move colourfulness, as a side effect. |
| speckle_noise | held-out | single | noise | `x + x * N(0, c)`, c = 0.06 to 0.20: multiplicative noise. Same reasoning. |
| gaussian_blur | held-out | set | sharpness, edge_density | Gaussian filter, sigma = 0.4 to 1.0 px. Blur removes fine detail, which Laplacian variance and edge density measure. The noise residual also falls (it is a high-frequency measure too). Since drift is unsigned it would read as "noise added", so it is excluded. |
| defocus_blur | calibration | set | sharpness, edge_density | disk kernel, radius 0.3 to 1.5. Same reasoning. |
| motion_blur | calibration | set | sharpness, edge_density | ImageMagick motion blur, radius 6 to 9, sigma 1 to 2.5, random angle. Same reasoning. |
| zoom_blur | held-out | set | sharpness, edge_density | mean of the image and its centre-zoomed copies, zoom up to 1.06 to 1.26: a radial blur. Same reasoning. |
| glass_blur | held-out | set (borderline) | sharpness, edge_density | Gaussian sigma = 0.05 to 0.4, then every pixel swapped with a random neighbour at offset -1 or 0 in each direction (`np.random.randint(-1, 1)` excludes the upper bound; one pass at s1-s3, two at s4-s5), then the same Gaussian again. The two blur stages put it in the blur set. **Borderline:** at s1 the blur (sigma 0.05) is negligible, so the corruption is almost only the swap. A swap is a permutation of pixels: it leaves brightness, contrast and colourfulness exactly unchanged and adds local discontinuities, which no feature describes. A sensitivity analysis moves it to "none" (section 4). |
| fog | held-out | set (borderline) | brightness, contrast | adds `c * plasma_fractal` (a smooth random field, the same in all channels, c = 0.2 to 1.5) and rescales by `max / (max + c)`: an additive field over the whole image plus a global range compression. Those two operations act on mean level and spread. Colourfulness also falls, because the rescale shrinks the opponent channels while the grey field cancels in them. That is a by-product of the range compression, excluded. **Borderline:** the plasma field has spatial structure, coarser at s1 (decay 3) and rougher at s5 (decay 1.75). A sensitivity analysis moves it to "none". |
| frost | held-out | none | - | `c0 * x + c1 * frost`, c0 = 1 down to 0.75, c1 = 0.2 up to 0.45, frost = a random 32x32 crop of one of five photographs of ice. The defining operation superimposes a structured texture that hides content. Brightness, edges and contrast move, but as properties of the overlay, not as a description of the occlusion. |
| snow | calibration | none | - | blends the image towards a brightened grey copy (weight 0.05 to 0.2) and adds a motion-blurred layer of bright flakes, twice. The flakes, occluding content, are the defining operation. The brightening wash is secondary. |
| spatter | held-out | none | - | blobs from a thresholded, smoothed noise field: pale-turquoise water splashes added on top (s1-s3) or brown mud replacing pixels (s4-s5). Occlusion by blobs. |
| brightness | calibration | single | brightness | HSV value channel `+ c`, c = 0.05 to 0.30. Changes in contrast and colourfulness through clipping and the HSV round trip are side effects. |
| contrast | calibration | single | contrast | `(x - mean) * c + mean` per channel, c = 0.75 down to 0.15. Colourfulness falls by the same factor (the per-channel scaling shrinks the opponent channels). That is a by-product of the contrast change, and naming it would point at the saturation mechanism. |
| saturate | held-out | single | colourfulness | HSV saturation `* c0 + c1`: desaturates at s1-s2 (c0 = 0.3, 0.1), oversaturates at s3-s5 (c0 = 1.5 to 2.5). |
| jpeg_compression | held-out | none | - | JPEG at quality 80 down to 40: 8x8 block DCT quantisation, producing blocking, ringing and loss of fine texture. Block quantisation is local and frequency-specific. The loss of fine detail resembles blur, but block quantisation, the defining mechanism, is not what any of the six statistics measures. |
| pixelate | calibration | none | - | box resize to 30, 28, 27, 24, 20 px and back to 32: a loss of resolution with blocky resampling. |
| elastic_transform | held-out | none | - | random affine (corner displacement up to 0.08 to 0.03 of the size) and a smooth random displacement field, bilinear resampling: a geometric warp. The intensity distribution is approximately preserved. The slight smoothing from interpolation is a by-product. |

**Held-out consequence.** Scorable held-out types (8 types, 40 batches): noise
family shot, impulse, speckle (15 batches); blur family glass, zoom, gaussian
(15); fog (5); saturate (5). No-admissible held-out types (4 types, 20 batches):
frost, spatter, elastic_transform, jpeg_compression. With the sensitivity
analysis, glass_blur and fog move to "none" and the scorable subset becomes 6
types, 30 batches.

## 4. Method, fixed in advance

- **Drift families.** KS is primary and Wasserstein is secondary, as in week 10.
  The drift values are the six `ks_*` and the six `w_*` columns of
  `results/stage2_drift.csv` (Wasserstein already divided by the reference
  standard deviation).
- **Corruption families for the breakdown.** These are the groups of Hendrycks &
  Dietterich, with the four extras placed as in their appendix. noise: gaussian,
  shot, impulse, speckle. blur: defocus, glass, motion, zoom, gaussian_blur.
  weather: snow, frost, fog, brightness, spatter. digital: contrast,
  elastic_transform, pixelate, jpeg_compression, saturate. The held-out set has
  three types in each family. The family is used only for the breakdown. The map
  above decides hits.
- **Value function.** For a coalition S of the six features, fit NNLS on the 35
  calibration batches (7 calibration types x 5 severities), with features S and
  target `accuracy_drop`. The weights are constrained >= 0. The intercept is
  free and fitted, not constrained. The empty coalition is the intercept-only
  fit, which predicts the mean calibration drop. v(S, batch) is that fit's
  prediction for the batch. There are 2^6 = 64 fits per family. They do not depend
  on the batch, so they are fitted once and reused.
- **Why an intercept.** Week 10's fit had none. Without one, a non-empty
  coalition would predict `w . d` while the empty one predicts the mean. Then
  v({j}) - v(empty) = w_j * d_j - mean, so a feature with zero weight in every fit
  would still receive a Shapley value, and the null-player property (section 6)
  would fail by construction. Fitting every coalition, the empty one included,
  with the same free intercept makes the game consistent. Consequence: v(full)
  is not the week 10 frozen model, and the frozen weights are not used by
  Shapley.
- **Fitting data.** Calibration types only, for every one of the 64 fits.
  Held-out rows are never used to fit anything. This is asserted in code.
- **Shapley values.** Exact, from the full coalition lattice:
  phi_j = sum over S not containing j of |S|! (6 - |S| - 1)! / 6! *
  (v(S + j) - v(S)). No sampling, no SHAP library.
- **Attribution.** The attributed factor is argmax_j phi_j. If several features
  tie for first place, there is no attribution, which counts as a miss on a
  scorable batch.
- **Margin.** raw margin = phi_(1) - phi_(2), the gap between the top two
  values. Normalised margin = raw margin / sum_j |phi_j|, in [0, 1]. An
  attribution is **confident** if its normalised margin is >= 0.25. The threshold
  was chosen here, before any margin was seen, and is not tuned.
- **Scoring.** A held-out batch whose type is in the single or set group is a
  **hit** if the attributed factor is admissible, otherwise a **miss**. Types in
  the none group are excluded from the hit rate and reported separately. All five
  severities are scored and none is filtered out.
- **Baseline.** Week 10's argmax(w_j * d_j) rule, as stored in
  `results/stage2_heldout.csv` (`dominant_feature_ks`, `dominant_feature_w`), on
  the same subset and scored with the same map.
- **Reported.** (1) Shapley hit rate on the scorable held-out subset. (2) The
  baseline's hit rate on the same subset. (3) A breakdown by family and by type.
  Hit counts per type are reported because the type is the sampling unit. (4) For
  the none group: which factor Shapley names, its normalised margin, and how many
  attributions are confident. Plus the combined Method B table: ATC-NE predicted
  drop as the magnitude, Shapley's top factor as the attribution, and the true
  drop.
- **Secondary, labelled as such.** (a) The sensitivity analysis with glass_blur
  and fog moved to "none". (b) Attribution on the calibration batches. That is
  in-sample, because the fits use them, so it is not evidence. It is reported only
  to show whether the attribution works even on the data it was fitted to.

## 5. Predictions

All on the held-out set, all exploratory. KS unless stated.

- **P1.** Shapley's hit rate on the 40 scorable batches is strictly higher than
  the week 10 rule's, which is already known to be 8 of 40.
- **P2 (noise family).** Shapley hits more of the 15 noise batches (shot,
  impulse, speckle) than the week 10 rule does, which is 3 of 15.
- **P3 (blur family, excluding glass).** Shapley names sharpness or edge density
  in at least 5 of the 10 zoom_blur and gaussian_blur batches. The week 10 rule
  does so in 0 of 10.
- **P4 (glass blur).** Shapley misses glass_blur in at least 3 of its 5 batches.
  This follows from CLAUDE.md's blind-spot list, which came from the held-out set,
  so it is not an independent test.
- **P5 (no-admissible group).** Shapley's attribution is confident (normalised
  margin >= 0.25) in at least 5 of the 20 no-admissible held-out batches. That is,
  the confident-wrong failure mode occurs. Shapley always names some feature, and
  nothing in the method lets it abstain.
- **P6 (Wasserstein, secondary).** Shapley-W's hit rate on the 40 scorable batches
  is at least the week 10 Wasserstein rule's hit rate on the same batches.

The report states, for each prediction, whether it held, with the counts. A
prediction that fails is reported as failed. None of them is restated after the
results are seen.

## 6. Verification, with tolerances fixed now

`tools/verify_week13.py` shares no code with `src/stage3_shapley.py` or
`src/stage3_attribution.py`. Its tolerances are fixed here and are not loosened
after the results are seen. If a check fails, the failure is reported.

- **Efficiency.** For every batch and family, |sum_j phi_j - (v(full) -
  v(empty))| <= 1e-10.
- **Null feature.** Any feature whose NNLS weight is zero in all 32 coalitions
  that contain it must have |phi| <= 1e-12 for every batch. The 1e-12 tolerance
  allows floating-point round-off only. If no feature qualifies on the real data,
  the check is reported as vacuous on the data. It is then run on a synthetic
  all-zero seventh feature, to test the value function's design.
- **Independent exact re-computation.** The 64 fits are redone with a different
  solver (bounded least squares, `scipy.optimize.lsq_linear`) and Shapley values
  are recomputed from them. Agreement within 1e-8 per value.
- **Permutation sampling.** 10,000 random feature orderings, the same for every
  batch, seed 0. The Monte Carlo estimate must agree with the recorded exact value
  within 4 Monte Carlo standard errors (plus 1e-12) for every batch, family and
  feature.
- **Leakage.** The recorded values agree with a calibration-only refit (within
  1e-8). They differ from a refit that includes the held-out rows by more than
  1e-6 somewhere. That shows they came from calibration only.

## 7. What this can and cannot establish

It can show whether, on these 12 held-out types, Shapley attribution over these
six features names the admissible factor more often than the week 10 rule. It can
show which families it fails on, and whether it is confidently wrong where no
answer exists. A failure is informative: if Shapley cannot name the factor even
here, the limit is the feature set, as week 11's diagnosis argued.

It cannot establish that Shapley attribution generalises to corruption types it
has not seen. Several things prevent that: the held-out types have been inspected
(section 2), there are only 8 scorable and 4 no-admissible types, and the 5
severities of one type share their images and their mechanism, so they are not
independent observations. A hit rate over 40 batches carries the weight of
roughly 8 observations, not 40. A success here is a reason to run the
confirmatory test on CIFAR-10-C-bar, not a substitute for it.
