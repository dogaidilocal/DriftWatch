# DriftWatch

Impact-weighted drift detection for label-free prediction of model performance
degradation. CMPE 490 research project, TED University, Fall 2026.
Student: Doğa İdil Öcal. Supervisor: Prof. Dr. Ayşenur Birtürk.

## The idea in one paragraph

A deployed model loses accuracy when incoming data stops resembling its training
data, and it does so silently — it keeps producing confident predictions that are
wrong more often than before. Measuring the loss needs labels, which production data
does not have. The usual workaround, drift detection, asks *did the input
distribution change?* and not *did that change cost anything?* DriftWatch measures
offline how much accuracy each kind of degradation actually costs, then uses those
measured costs to weight a label-free drift score computed at deployment time.

The differentiator against the label-free performance-estimation literature is
diagnostic, not predictive: competing estimators output one number, while an
impact-weighted score also names *which factor* is responsible.

## Where the project stands

**Stage 1 is complete.** 19 CIFAR-10-C corruption types × 5 severities = 95
measurements, in `results/stage1_accuracy.csv`.

- Clean accuracy 0.9260 over the full 10,000 test images, matching the figure
  published for this checkpoint to four decimal places.
- Clean labels agree element by element with the CIFAR-10-C label file. This matters:
  the benchmark assumes every severity block reuses the clean labels in order, and a
  violation would have depressed every accuracy figure while still looking plausible.
- **Headline finding:** at severity 5 the accuracy drop ranges from 5.8 points
  (brightness) to 70.4 points (gaussian noise) — a **12.1× spread** among corruptions
  carrying the same severity label. This is the premise the whole method rests on,
  and it is now measured rather than assumed.
- Four corruption types are genuinely non-monotonic in severity (tested against
  sampling error; five of seven upward transitions survive at z > 2.6).
- Glass blur costs 45.9 points at severity 1 while defocus blur costs 0.9 — same
  family, same label. Weights must be learned from features, not assigned per family.

**Stage 2, weeks 8–9 done (24 Nov, K=2000 override).** `src/stage2_features.py`
caches the six features to `cache/stage2_features.npz` (gitignored) and draws
`figures/stage2_feature_histograms.png`; `src/stage2_drift.py` writes
`results/stage2_drift.csv`, one row per batch (95 corrupted + 1 clean null batch).

- Reference = clean test images [K, 10000); every batch is images [0, K), so the two
  sides are disjoint. The clean [0, K) row is the noise floor (unweighted KS 0.017;
  KS 5% critical value 0.034). Only pixelate s1 stays below it on every feature.
- MMD uses one kernel width fixed from the reference (`drift.reference_gamma`). The
  default per-call median heuristic rescales the kernel per batch and makes MMD
  values incomparable across batches.
- **Preliminary RQ2:** Spearman with accuracy drop over 95 batches is only ~0.5
  (unweighted KS 0.49, unweighted Wasserstein 0.54, MMD 0.54). Within one corruption
  drift ranks severity almost perfectly (ρ ≈ 1 for 15 of 19); the failure is
  *across* corruptions. Contrast and fog move features a lot and cost little;
  pixelate, JPEG and glass blur cost 20–52 points while barely moving any feature.
  Week 10 risk: weighting rescales features but cannot help where no feature moves.

**Week 10 done (4 Dec, K=2000 override). Held-out has been used; it is spent.**
Split is now 7 calibration corruptions (35 batches) / 12 held-out (60 batches) —
the four CIFAR-10-C extras went to held-out. `src/stage2_weights.py` fits NNLS
weights on calibration only → `results/stage2_weights.json` (frozen in commit
a328188 before evaluation). `src/stage2_evaluate.py` ran the held-out comparison once
→ `results/stage2_heldout.csv`, `stage2_comparison.csv`, `stage2_atc.csv`; it refuses
to run again while `stage2_heldout.csv` exists.

- **Negative result, to be reported as such.** Held-out Spearman with accuracy drop:
  unweighted KS 0.451, impact-weighted KS 0.317 (primary; difference −0.13, 95%
  cluster-bootstrap CI [−0.38, +0.04]), ATC-NE 0.988. Wasserstein (secondary):
  unweighted 0.532, weighted 0.597. ATC beats every drift score by a wide margin.
- Calibration already warned: LOCO Spearman of the KS weights was 0.31.
- NNLS kept 3 of 6 KS weights (noise 0.29, colourfulness 0.37, edge density 0.02), so
  dominant_feature only ever says noise or colourfulness — it names "noise" for all
  three blurs. Attribution as built is not credible.
- `tools/verify_week10.py` recomputes every week 10 number independently; output in
  `results/verify_week10.log`. It found one inconsistency: ATC's `pred_drop` used
  0.9265 (its calibration set's accuracy) as baseline, `accuracy_drop` uses 0.9240.
  Corrected 5 Dec by `tools/correct_atc_reference.py`, no re-run: only `pred_drop` and
  ATC MAE changed (NE 0.0491 → 0.0512, MC 0.0681 → 0.0703). ATC overestimates
  accuracy in 56/60 held-out batches; the old offset had been masking part of that.
- Do not refit or change features against these held-out numbers. Any new method
  needs a new, untouched evaluation set.

## Current task — week 13, Method B

Week 10 produced a negative result for impact weighting and a diagnosis for
why. Stage 2's six features measure global, first-order pixel statistics;
the model depends on local spatial structure. Where the two coincide the
method works: within a single corruption type, the rank correlation between
drift score and accuracy drop across its five severities averages 0.908 for
unweighted KS and 0.89 for weighted KS. Where they diverge it fails: across
corruption types the same correlation falls to roughly 0.2-0.5 and never
approaches the within-type value — unweighted KS averaged over severities is
0.23, weighted KS at severity 5 is 0.53, and the per-severity values span
-0.24 to 0.58 at n = 12, so no single figure is quoted. The silent cases —
jpeg_compression, pixelate, glass blur — are the damaging ones. The oracle
ceiling, the highest Spearman any non-negative linear weighting of the
present six features can reach when maximised with access to the held-out
accuracy drops, is 0.606 for KS and 0.696 for Wasserstein, against ATC's
0.988. For reference, the NNLS least-squares fit to the same held-out data
reaches 0.573 and 0.639; least squares does not maximise Spearman, so that
is not the ceiling. No linear weighting of these six features closes the gap
to ATC, so the problem is the feature set and not the weighting. Every
figure here is reproduced by tools/diagnosis_week11.py into
results/diagnosis_week11.log, which is the source of record.

Two revised methods follow from that diagnosis.

**Method B — ATC + Shapley attribution (week 13, current).** ATC predicts
the magnitude of the drop well but names no factor. Shapley values over the
six features, computed by refitting NNLS on every feature subset
(2^6 = 64 exact coalitions, calibration types only), provide the
attribution that ATC lacks. Expected to improve on week 10's
argmax(w_j * d_j) rule for the noise and blur families and still to fail on
the blind-spot group, because no method can read a factor the features do
not measure. Predictions are pre-registered in results/stage3_prereg.md
before evaluation runs. Needs no new data, and is therefore reported as
exploratory rather than confirmatory. The held-out set has already been used
once, and the blind-spot families were identified from it, so a
pre-registered prediction that Shapley fails on jpeg_compression and glass
blur is not an independent test. Pre-registration still fixes the
ground-truth attribution map, which is derived from each corruption's
definition and not from any measurement. Note also that the sampling unit for
an attribution claim is the corruption type, not the batch, and all 19 types
are spent: more images of the same types would give a fresh sample but not a
fresh test. A confirmatory test requires a perceptually dissimilar corruption
set — CIFAR-10-C-bar (Mintun et al., NeurIPS 2021) — which is also what
Method A needs.

**Method A — targeted feature extension (week 12 in the plan, after B).**
Add features that respond to local structure (blockiness after Wang, Bovik
& Evans 2000; high-frequency energy) and re-run Stage 2 and the weighting.
This is a controlled test, not a fishing expedition: which corruption types
should move is stated in advance. It requires a fresh evaluation set,
because the current held-out set is spent — either the unused CIFAR-10-C
images beyond [0, K) or CIFAR-100-C.

## First-time setup on the user's machine

The working copy at `C:\Users\Ismail Ocal\Documents\driftwatch` is a plain folder,
not a git clone, so files arrive there by being written rather than pulled. It
therefore holds the code and the data but not `index.html`, which lives in the
GitHub repository and serves the project site. Nothing depends on that file locally.

Three things are missing until setup is done, and all three are expected:

```powershell
# 1. virtual environment
python -m venv .venv
.venv\Scripts\Activate.ps1          # if blocked: Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
pip install -r requirements.txt

# 2. corrupted data, rebuilt from the transfer chunks already in _transfer\
$env:DW_IMAGES_PER_SEVERITY = "2000"
python tools\unpack_subsample.py _transfer

# 3. clean data — the archive is ALREADY in the user's Downloads folder.
#    Do not tell her to download it again.
tar -xzf "$env:USERPROFILE\Downloads\cifar-10-python.tar.gz" -C data
```

After this, `data\CIFAR-10-C\` holds 19 corruptions and `data\cifar-10-batches-py\`
holds the clean test set.

## Running the code

Everything is CPU-only. No training ever happens — the model is used for inference
only.

```powershell
.venv\Scripts\Activate.ps1
$env:DW_IMAGES_PER_SEVERITY = "2000"    # REQUIRED, see below
python src\stage1_sweep.py --limit 2000 --corruptions gaussian_noise brightness
```

**`DW_IMAGES_PER_SEVERITY` is the single most common source of confusion.** The real
CIFAR-10-C files hold 10,000 images per severity block; the local copy holds 2,000,
rebuilt from transfer chunks by `tools/unpack_subsample.py` because the full 2.9 GB
set transfers at about 2 MB/s over the available link. Without the variable the
loader expects 50,000-row arrays and fails. It is per-terminal-session, so it must be
set again in every new terminal.

Any result produced with the override must say so. Sampling error is roughly one
percentage point, and differences of that order are not read as real.

## Layout

```
src/config.py          paths, corruption lists, normalisation, calibration/held-out split
src/data.py            load_corruption() with severity slicing; load_clean() from local pickle
src/model.py           load_model() from local weights with strict=True; predict(); accuracy()
src/resnet20.py        CIFAR ResNet-20, written to match the published checkpoint
src/features.py        the six image features
src/drift.py           per_feature_drift, unweighted/weighted score, dominant_feature, mmd_rbf
src/stage1_sweep.py    the benchmark sweep
src/stage1_figures.py  accuracy-severity curves and ranked-drop figure
src/stage2_features.py six features for clean + all batches, cached; sanity histograms
src/stage2_drift.py    per-batch KS / Wasserstein / MMD joined with accuracy drop
src/stage2_weights.py  week 10: NNLS impact weights, fitted on calibration corruptions only
src/stage2_evaluate.py week 10: the one held-out evaluation; refuses to run again
src/stage3_shapley.py  week 13: exact Shapley, NNLS + free intercept on calibration only,
                       all 64 coalitions per drift family
src/stage3_attribution.py  week 13: argmax-Shapley attribution scored against the
                       pre-registered map; refuses to run again while stage3_report.md exists
results/stage2_drift.csv        one row per batch (95 + clean null), from stage2_drift.py
results/stage2_weights.json     frozen KS and Wasserstein weights, from stage2_weights.py
results/stage2_heldout.csv      60 held-out batches: drift, weighted score, dominant
                                feature, ATC; from stage2_evaluate.py
results/stage2_comparison.csv   Spearman, p-value, cluster-bootstrap CI, MAE per signal
results/stage2_atc.csv          ATC-NE / ATC-MC accuracy and predicted drop, all 96 batches
results/verify_week10.log       saved output of tools/verify_week10.py
results/diagnosis_week11.log    within / across Spearman and the oracle ceiling; the
                                source of record for the week 13 diagnosis figures
results/stage3_prereg.md        week 13 pre-registration (commit e9f5ba0, before any code):
                                attribution map, value function, predictions, tolerances
results/stage3_coalitions.csv   the 128 coalition fits (intercept, weights, fit rows)
results/stage3_shapley.csv      per batch: v(empty), v(full), six Shapley values, KS and W
results/stage3_attribution.csv  per batch: attributed factor, hit/miss, margin, week 10
                                baseline; held-out rows labelled exploratory
results/stage3_combined.csv     Method B output, held-out: ATC-NE magnitude + Shapley
                                factor + true drop; exploratory
results/stage3_report.md        the four pre-registered quantities and P1-P6; exploratory
results/verify_week13.log       saved output of tools/verify_week13.py
tests/test_slicing.py  verifies severity slicing against known per-block offsets
tools/unpack_subsample.py
tools/verify_week10.py          recomputes every week 10 number independently; writes no file
tools/correct_atc_reference.py  5 Dec correction: ATC pred_drop measured from 0.9240;
                                rewrote the ATC columns of stage2_atc, stage2_heldout
                                and stage2_comparison in place
tools/diagnosis_week11.py       recomputes the diagnosis figures from results/ only;
                                the oracle uses held-out labels (upper bound, not a result)
tools/verify_week13.py          recomputes Stage 3 independently (own solver, own Shapley
                                formula, no src/ imports); writes verify_week13.log
data/CIFAR-10-C/       19 corruptions, 2,000 images per severity block
data/cifar-10-batches-py/   clean CIFAR-10, extracted from cifar-10-python.tar.gz
weights/cifar10_resnet20.pt
results/stage1_accuracy.csv
index.html             the project site, published at dogaidilocal.github.io/DriftWatch
```

**Data layout.** Each CIFAR-10-C `.npy` is `(5*K, 32, 32, 3)` uint8 with severity
blocks stacked consecutively, K images each. Severity *s* is rows
`[(s-1)*K : s*K]`. `labels.npy` holds K labels, reused for every block.

**Features (6):** sharpness (Laplacian variance), noise (residual after light blur),
brightness, contrast, edge density (Canny), colourfulness.

**Model:** `chenyaofo/pytorch-cifar-models`, id `cifar10_resnet20`, weight file
`cifar10_resnet20-4118986f.pt`, 272,474 parameters. Normalisation mean
(0.4914, 0.4822, 0.4465), std (0.2023, 0.1994, 0.2010).

## Conventions and decisions already made

- **Weights are fitted by non-negative least squares.** Ordinary least squares can
  assign a negative coefficient under collinearity, which would read as "drift in this
  feature predicts higher accuracy" — uninterpretable, and it would break the
  attribution output, since the dominant feature is only well defined when
  contributions cannot cancel.
- **Drift values must share a scale before regression.** KS statistics are bounded in
  [0, 1] and dimensionless; Wasserstein distances carry the feature's units and are
  divided by the reference standard deviation. Always the *statistic*, never the
  p-value.
- **Calibration and held-out corruption types are split in advance** (see
  `config.py`). Weights are fitted on one subset and evaluated on the disjoint one.
  Justified by Mintun et al. (NeurIPS 2021), who showed methods tuned on the original
  15 corruptions transfer poorly to a perceptually dissimilar set.
- **Weights load with `strict=True`** so a mismatch fails loudly instead of leaving
  part of the network randomly initialised.
- Baselines to beat: an unweighted drift score, and ATC (Garg et al., ICLR 2022).
  Metrics: Spearman correlation, AUROC, detection delay, attribution accuracy.

## Working with the user

The user is working through this herself, step by step, in VS Code. Explain what each
step does and why before running it; do not run ahead and complete the task for her.
She is a capable programmer but new to this domain, so define domain terms the first
time they appear and keep English technical terms even when writing Turkish.

## Environment gotchas

These cost real time to discover. Do not re-litigate them.

- **`torch.hub.load` fails with HTTP 400** from every environment tried. This is why
  `src/resnet20.py` defines the architecture locally and `load_model()` reads a local
  weight file. Do not restore the `torch.hub` path.
- **`cs.toronto.edu`, Zenodo, HuggingFace, `download.pytorch.org` and the arXiv API
  are not reachable** from the cloud sandbox. PyPI, GitHub raw and GitHub releases
  are. Datasets have to be downloaded in a browser. On the user's own machine with a
  normal terminal there is no such restriction.
- Severity slicing and strict weight loading are the two steps that can be silently
  wrong, which is why both have explicit checks. Keep them.

## Deliverables

| Item | Weight | Status |
|---|---|---|
| Research Statement | 4% | Submitted |
| Progress Report 1 — literature survey | 8% | Submitted 13 Nov |
| Progress Report 2 — proposed method in detail | 8% | Submitted |
| Final Report — conference-paper level | 50% | Due Wed 31 Dec |
| Online Presentation | 30% | January |

The published site lives in `index.html` at the repository root and is served from
the default branch by GitHub Pages. It carries the real Stage 1 figures; keep it in
step with `results/stage1_accuracy.csv` when numbers change.
