# Stage 3 report: Method B, Shapley attribution on top of ATC

> **EXPLORATORY, NOT CONFIRMATORY.** Every held-out number in this report is exploratory. The held-out set was used once already, in week 10. The blind-spot types were identified from it. The week 10 rule's per-batch attributions were known when the predictions were written. The sampling unit is the corruption type (8 scorable, 4 no-admissible held-out types), not the batch. A confirmatory test needs a perceptually dissimilar corruption set (CIFAR-10-C-bar, Mintun et al. 2021). See `results/stage3_prereg.md`, sections 2 and 7.

Pre-registration: `results/stage3_prereg.md`, commit e9f5ba0, made before any Stage 3 code existed. The Shapley values come from `src/stage3_shapley.py`: NNLS with a free intercept, fitted on the 35 calibration batches only, all 64 coalitions, exact. The attribution is argmax phi, scored against the pre-registered map. Drift values carry the K = 2000 images-per-severity override. The verification is in `tools/verify_week13.py` and `results/verify_week13.log` (step 4).

## 1-2. Attribution accuracy on the scorable held-out subset (exploratory)

40 batches: 8 types x 5 severities, the types with an admissible feature.

| drift family | Shapley (argmax phi) | week 10 rule (argmax w*d) |
|---|---|---|
| KS (primary) | 10 / 40 = 0.250 | 8 / 40 = 0.200 |
| Wasserstein (secondary) | 11 / 40 = 0.275 | 20 / 40 = 0.500 |

Sensitivity analysis (pre-registered, secondary): glass_blur and fog moved to "none", 30 batches.

| drift family | Shapley | week 10 rule |
|---|---|---|
| KS | 7 / 30 = 0.233 | 8 / 30 = 0.267 |
| Wasserstein | 5 / 30 = 0.167 | 15 / 30 = 0.500 |

KS: in 12 of 60 held-out batches the largest phi is <= 0 (within the 1e-12 round-off tolerance: brightness's phi is 0 up to round-off). No feature raises the predicted drop above the calibration mean, and the argmax then names the least negative one. Named in those batches: brightness 12; outcomes: unscored 9, miss 3.

Wasserstein: in 11 of 60 held-out batches the largest phi is <= 0 (within the 1e-12 round-off tolerance: brightness's phi is 0 up to round-off). No feature raises the predicted drop above the calibration mean, and the argmax then names the least negative one. Named in those batches: brightness 11; outcomes: unscored 8, miss 3.

## 3. Breakdown by corruption family and type (exploratory)

Hits out of 5 severities per type. The type is the sampling unit.

| family | type | group | admissible | Shapley KS: named | KS hits | week 10 KS hits | Shapley W: named | W hits | week 10 W hits |
|---|---|---|---|---|---|---|---|---|---|
| noise | impulse_noise | single | noise | colourfulness 5 | 0/5 | 0/5 | sharpness 5 | 0/5 | 0/5 |
| noise | shot_noise | single | noise | colourfulness 5 | 0/5 | 2/5 | sharpness 3, brightness 1, colourfulness 1 | 0/5 | 0/5 |
| noise | speckle_noise | single | noise | colourfulness 5 | 0/5 | 1/5 | colourfulness 2, sharpness 2, brightness 1 | 0/5 | 0/5 |
| blur | gaussian_blur | set | edge_density+sharpness | noise 3, brightness 1, sharpness 1 | 1/5 | 0/5 | noise 4, brightness 1 | 0/5 | 5/5 |
| blur | glass_blur | set (borderline) | edge_density+sharpness | sharpness 3, brightness 2 | 3/5 | 0/5 | sharpness 5 | 5/5 | 5/5 |
| blur | zoom_blur | set | edge_density+sharpness | noise 4, sharpness 1 | 1/5 | 0/5 | noise 5 | 0/5 | 5/5 |
| weather | fog | set (borderline) | brightness+contrast | colourfulness 5 | 0/5 | 0/5 | colourfulness 4, contrast 1 | 1/5 | 0/5 |
| weather | frost | none | (none) | brightness 2, colourfulness 2, contrast 1 | - | - | brightness 2, contrast 2, colourfulness 1 | - | - |
| weather | spatter | none | (none) | sharpness 3, brightness 1, edge_density 1 | - | - | sharpness 5 | - | - |
| digital | elastic_transform | none | (none) | noise 2, sharpness 2, brightness 1 | - | - | noise 3, brightness 1, sharpness 1 | - | - |
| digital | jpeg_compression | none | (none) | brightness 5 | - | - | brightness 5 | - | - |
| digital | saturate | single | colourfulness | colourfulness 5 | 5/5 | 5/5 | colourfulness 5 | 5/5 | 5/5 |

| family | scorable batches | Shapley KS hits | week 10 KS hits | Shapley W hits | week 10 W hits |
|---|---|---|---|---|---|
| noise | 15 | 0 | 3 | 0 | 0 |
| blur | 15 | 5 | 0 | 5 | 15 |
| weather | 5 | 0 | 0 | 1 | 0 |
| digital | 5 | 5 | 5 | 5 | 5 |

## 4. No-admissible group: what Shapley names, and how confidently (exploratory)

20 batches: frost, spatter, elastic_transform, jpeg_compression. No answer is correct here. "Confident" means a normalised margin >= 0.25, where the margin is (phi_1 - phi_2) / sum |phi|.

| type | drift family | named (s1 to s5) | normalised margin (s1 to s5) | confident |
|---|---|---|---|---|
| elastic_transform | KS | brightness, sharpness, sharpness, noise, noise | 0.02, 0.05, 0.00, 0.07, 0.15 | 0/5 |
| elastic_transform | Wasserstein | brightness, sharpness, noise, noise, noise | 0.03, 0.10, 0.04, 0.11, 0.09 | 0/5 |
| frost | KS | brightness, brightness, contrast, colourfulness, colourfulness | 0.01, 0.01, 0.01, 0.06, 0.23 | 0/5 |
| frost | Wasserstein | brightness, brightness, contrast, contrast, colourfulness | 0.02, 0.01, 0.00, 0.01, 0.06 | 0/5 |
| jpeg_compression | KS | brightness, brightness, brightness, brightness, brightness | 0.02, 0.02, 0.02, 0.02, 0.02 | 0/5 |
| jpeg_compression | Wasserstein | brightness, brightness, brightness, brightness, brightness | 0.02, 0.02, 0.02, 0.03, 0.03 | 0/5 |
| spatter | KS | brightness, sharpness, edge_density, sharpness, sharpness | 0.02, 0.13, 0.04, 0.11, 0.26 | 1/5 |
| spatter | Wasserstein | sharpness, sharpness, sharpness, sharpness, sharpness | 0.09, 0.54, 0.40, 0.66, 0.66 | 4/5 |

KS: confident in 1 of 20 no-admissible batches. Median normalised margin 0.021 there, against 0.300 among the 10 scorable hits (descriptive).

Wasserstein: confident in 4 of 20 no-admissible batches. Median normalised margin 0.033 there, against 0.435 among the 11 scorable hits (descriptive).

## Method B output (exploratory)

`results/stage3_combined.csv`: one row per held-out batch, with ATC-NE's predicted drop as the magnitude (MAE 0.0512 against the true drop), Shapley-KS's top factor as the attribution, and the true drop.

## Pre-registered predictions (exploratory)

| | prediction | observed | held? |
|---|---|---|---|
| P1 | Shapley KS hit rate on 40 scorable > week 10 rule's (known: 8/40) | 10/40 vs 8/40 | yes |
| P2 | noise family: Shapley KS hits > week 10 rule's (3/15) | 0/15 vs 3/15 | **no** |
| P3 | zoom_blur + gaussian_blur: Shapley KS names sharpness or edge density in >= 5 of 10 | 2/10 | **no** |
| P4 | glass_blur: Shapley KS misses in >= 3 of 5 (not an independent test) | 2/5 missed | **no** |
| P5 | no-admissible group: Shapley KS confident (margin >= 0.25) in >= 5 of 20 | 1/20 | **no** |
| P6 | Wasserstein: Shapley W hit rate on 40 scorable >= week 10 W rule's | 11/40 vs 20/40 | **no** |

The week 10 KS rule scores 8/40 here, as the pre-registration stated in advance.

Robustness of P1 under the pre-registered sensitivity analysis (glass_blur and fog moved to "none"): Shapley KS 7/30 vs week 10 rule 8/30, so P1 does not hold there. Shapley KS's hits on glass_blur: 3/5.

## Secondary: calibration batches, in-sample (not evidence)

The 64 fits used these rows, so this only shows whether the attribution works even on the data it was fitted to.

| type | admissible | Shapley KS: named | KS hits | Shapley W: named | W hits |
|---|---|---|---|---|---|
| brightness | brightness | colourfulness 4, brightness 1 | 1/5 | colourfulness 4, brightness 1 | 1/5 |
| contrast | contrast | edge_density 4, contrast 1 | 1/5 | edge_density 4, contrast 1 | 1/5 |
| defocus_blur | edge_density+sharpness | noise 2, sharpness 2, brightness 1 | 2/5 | noise 3, brightness 1, sharpness 1 | 1/5 |
| gaussian_noise | noise | colourfulness 5 | 0/5 | sharpness 3, colourfulness 2 | 0/5 |
| motion_blur | edge_density+sharpness | noise 4, sharpness 1 | 1/5 | noise 4, sharpness 1 | 1/5 |

- KS: 5 / 25 in-sample.
- Wasserstein: 4 / 25 in-sample.

