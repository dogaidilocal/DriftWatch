"""Stage 2, week 10 (part 2) — the one held-out evaluation.

Compares three label-free signals on the held-out corruptions:
  1. unweighted drift   — mean per-feature drift (stage2_drift.csv)
  2. impact-weighted    — weighted_score() with the weights frozen in
                          results/stage2_weights.json (fitted on calibration only)
  3. ATC                — Average Thresholded Confidence, Garg et al. (ICLR 2022)

and reports each one's Spearman correlation with the measured accuracy_drop, plus
the dominant feature the weighted score names for every held-out batch.

Nothing here is fitted on corrupted data. The weights are read, not refitted. ATC
is calibrated on clean data only:
  - temperature T fitted by NLL on the clean reference, images [K, 10000)
  - score s(x): negative entropy of softmax(logits / T)   (ATC-NE, primary)
                max softmax probability                    (ATC-MC, secondary)
  - threshold t chosen so that the fraction of clean reference images with
    s < t equals the clean reference error rate
  - predicted accuracy of a batch = fraction of its images with s >= t
  - predicted drop = clean accuracy of images [0, K) - predicted accuracy, the
    same baseline accuracy_drop uses (corrected 5 Dec 2026; see the comment where
    the drop is computed)
The reference is the same clean split the drift tests use, disjoint from the
images [0, K) that every corrupted batch is made from.

Held-out is used once. The script refuses to overwrite an existing held-out result;
that file's existence is the record that the evaluation has been run.

Uncertainty: 95% intervals from a cluster bootstrap over held-out corruption types
(10,000 resamples, seed 0). Batches of one corruption are not independent, so
corruptions, not batches, are resampled. With 12 clusters the intervals are wide.

Usage:
    $env:DW_IMAGES_PER_SEVERITY = "2000"
    python src/stage2_evaluate.py
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar
from scipy.special import log_softmax, softmax
from scipy.stats import spearmanr

from config import HELDOUT_CORRUPTIONS, IMAGES_PER_SEVERITY, RESULTS_DIR, SEED, SEVERITIES
from data import load_clean, load_corruption
from drift import dominant_feature, weighted_score
from features import FEATURE_NAMES
from model import load_model, predict_logits

K = IMAGES_PER_SEVERITY
DRIFT_CSV = RESULTS_DIR / "stage2_drift.csv"
STAGE1_CSV = RESULTS_DIR / "stage1_accuracy.csv"
WEIGHTS_JSON = RESULTS_DIR / "stage2_weights.json"
ATC_CSV = RESULTS_DIR / "stage2_atc.csv"
HELDOUT_CSV = RESULTS_DIR / "stage2_heldout.csv"
COMPARE_CSV = RESULTS_DIR / "stage2_comparison.csv"
N_BOOT = 10_000


# --- ATC -------------------------------------------------------------------

def fit_temperature(logits, labels):
    def nll(log_t):
        return -log_softmax(logits / np.exp(log_t), axis=1)[np.arange(len(labels)), labels].mean()
    res = minimize_scalar(nll, bounds=(np.log(0.05), np.log(20.0)), method="bounded")
    return float(np.exp(res.x))


def atc_scores(logits, T):
    p = softmax(logits / T, axis=1)
    ne = (p * np.log(np.clip(p, 1e-12, None))).sum(axis=1)   # negative entropy, <= 0
    mc = p.max(axis=1)
    return {"ne": ne, "mc": mc}


def atc_threshold(scores, error_rate):
    """t such that mean(scores < t) == error_rate (up to one image)."""
    s = np.sort(scores)
    return float(s[int(np.floor(error_rate * len(s)))])


# --- evaluation helpers ----------------------------------------------------

def cluster_bootstrap(df, cols, diffs, rng):
    names = df["corruption"].unique()
    groups = {n: df[df.corruption == n] for n in names}
    rhos = {c: [] for c in cols}
    for _ in range(N_BOOT):
        sample = pd.concat([groups[n] for n in rng.choice(names, len(names), replace=True)])
        y = sample["accuracy_drop"]
        for c in cols:
            rhos[c].append(spearmanr(sample[c], y).statistic)
    rhos = {c: np.array(v) for c, v in rhos.items()}
    ci = {c: np.nanpercentile(v, [2.5, 97.5]) for c, v in rhos.items()}
    dci = {(a, b): np.nanpercentile(rhos[a] - rhos[b], [2.5, 97.5]) for a, b in diffs}
    return ci, dci


def main():
    if HELDOUT_CSV.exists():
        raise SystemExit(f"{HELDOUT_CSV.name} already exists: the held-out evaluation has "
                         "been run. It is run once; delete the file only if you mean to "
                         "discard that result, and say so in the report.")

    print(f"K = {K} images per batch"
          + ("  (DW_IMAGES_PER_SEVERITY override)" if K != 10_000 else ""))
    frozen = json.loads(WEIGHTS_JSON.read_text())
    if frozen["images_per_severity"] != K:
        raise SystemExit("weights were fitted with a different K")

    # ---- ATC: calibrate on clean reference, apply to every batch -----------
    model = load_model()
    clean_imgs, clean_labels = load_clean()
    ref_logits = predict_logits(model, clean_imgs[K:])
    ref_labels = clean_labels[K:]
    ref_acc = float((ref_logits.argmax(1) == ref_labels).mean())
    T = fit_temperature(ref_logits, ref_labels)
    ref_scores = atc_scores(ref_logits, T)
    thresholds = {k: atc_threshold(v, 1 - ref_acc) for k, v in ref_scores.items()}
    print(f"ATC calibration on clean [{K}, {len(clean_imgs)}): accuracy {ref_acc:.4f}, "
          f"T = {T:.3f}, t_NE = {thresholds['ne']:.4f}, t_MC = {thresholds['mc']:.4f}")

    s1 = pd.read_csv(STAGE1_CSV).set_index(["corruption", "severity"])
    clean_baseline = float(s1.loc[("clean", 0), "accuracy"])   # images [0, K)
    batches = [("clean", 0)] + [(n, s) for n in sorted({c for c, _ in s1.index if c != "clean"})
                                for s in SEVERITIES]
    rows = []
    for name, sev in batches:
        if name == "clean":
            imgs, labels = clean_imgs[:K], clean_labels[:K]
        else:
            imgs, labels = load_corruption(name, sev)
        logits = predict_logits(model, imgs)
        acc = float((logits.argmax(1) == labels).mean())
        if abs(acc - s1.loc[(name, sev), "accuracy"]) > 1e-9:
            raise SystemExit(f"{name} s{sev}: accuracy {acc} != Stage 1 "
                             f"{s1.loc[(name, sev), 'accuracy']}; inference has changed")
        sc = atc_scores(logits, T)
        r = {"corruption": name, "severity": sev, "accuracy": acc,
             "accuracy_drop": float(s1.loc[(name, sev), "accuracy_drop"])}
        for k in ("ne", "mc"):
            pred_acc = float((sc[k] >= thresholds[k]).mean())
            r[f"atc_{k}_accuracy"] = pred_acc
            # CORRECTION, 5 Dec 2026. The run that produced the held-out results
            # computed this as ref_acc - pred_acc, with ref_acc = 0.9265 (clean
            # [K, 10000), the ATC calibration set), while accuracy_drop is measured
            # from 0.9240 (clean [0, K)). The baselines differed, so ATC's MAE carried
            # a constant 0.0025 offset. Found by tools/verify_week10.py. The saved
            # results were corrected by tools/correct_atc_reference.py WITHOUT
            # re-running this script: only the pred_drop columns and the ATC MAE
            # changed. Spearman values and CIs are untouched, since a constant shift
            # leaves every rank unchanged. ref_acc still sets the ATC threshold.
            r[f"atc_{k}_pred_drop"] = clean_baseline - pred_acc
        rows.append(r)
    atc = pd.DataFrame(rows)
    atc.to_csv(ATC_CSV, index=False, float_format="%.6g")
    print(f"Inference matches Stage 1 on all {len(atc)} batches. Wrote {ATC_CSV.name}")

    # ---- held-out table: the one evaluation --------------------------------
    drift = pd.read_csv(DRIFT_CSV)
    ho = drift[drift["corruption"].isin(HELDOUT_CORRUPTIONS)].copy()
    if set(ho["corruption"]) != set(HELDOUT_CORRUPTIONS):
        raise SystemExit("held-out corruptions missing from the drift table")
    ho = ho.merge(atc[["corruption", "severity", "atc_ne_pred_drop", "atc_mc_pred_drop",
                       "atc_ne_accuracy", "atc_mc_accuracy"]],
                  on=["corruption", "severity"], how="left", validate="one_to_one")

    for fam, spec in frozen["families"].items():
        w = spec["weights"]
        d = [{f: r[f"{fam}_{f}"] for f in FEATURE_NAMES} for _, r in ho.iterrows()]
        ho[f"weighted_{fam}"] = [weighted_score(x, w) for x in d]
        ho[f"dominant_feature_{fam}"] = [dominant_feature(x, w) for x in d]

    keep = ["corruption", "severity", "accuracy", "accuracy_drop",
            "unweighted_ks", "weighted_ks", "dominant_feature_ks",
            "unweighted_w", "weighted_w", "dominant_feature_w",
            "atc_ne_accuracy", "atc_ne_pred_drop", "atc_mc_accuracy", "atc_mc_pred_drop"]
    ho = ho[keep].sort_values(["corruption", "severity"]).reset_index(drop=True)
    ho.to_csv(HELDOUT_CSV, index=False, float_format="%.6g")

    methods = [  # (column, label, role)
        ("unweighted_ks", "unweighted drift (KS)", "primary"),
        ("weighted_ks", "impact-weighted drift (KS)", "primary"),
        ("atc_ne_pred_drop", "ATC-NE", "primary"),
        ("unweighted_w", "unweighted drift (Wasserstein)", "secondary"),
        ("weighted_w", "impact-weighted drift (Wasserstein)", "secondary"),
        ("atc_mc_pred_drop", "ATC-MC", "secondary"),
    ]
    cols = [m[0] for m in methods]
    diffs = [("weighted_ks", "unweighted_ks"), ("weighted_ks", "atc_ne_pred_drop"),
             ("weighted_w", "unweighted_w")]
    ci, dci = cluster_bootstrap(ho, cols, diffs, np.random.default_rng(SEED))

    y = ho["accuracy_drop"]
    comp = []
    for col, label, role in methods:
        rho, p = spearmanr(ho[col], y)
        mae = float(np.abs(ho[col] - y).mean()) if col.startswith(("weighted", "atc")) else np.nan
        comp.append({"method": label, "column": col, "role": role, "n_batches": len(ho),
                     "spearman": rho, "p_value": p, "ci_low": ci[col][0], "ci_high": ci[col][1],
                     "mae_drop": mae})
    for a, b in diffs:
        comp.append({"method": f"difference: {a} - {b}", "column": f"{a}-{b}", "role": "difference",
                     "n_batches": len(ho),
                     "spearman": spearmanr(ho[a], y).statistic - spearmanr(ho[b], y).statistic,
                     "p_value": np.nan, "ci_low": dci[(a, b)][0], "ci_high": dci[(a, b)][1],
                     "mae_drop": np.nan})
    comp = pd.DataFrame(comp)
    comp.to_csv(COMPARE_CSV, index=False, float_format="%.6g")

    # ---- report ------------------------------------------------------------
    n_c = ho["corruption"].nunique()
    print(f"\nHELD-OUT: {len(ho)} batches, {n_c} corruptions. Spearman with accuracy_drop "
          f"(95% cluster-bootstrap CI over corruptions):")
    for r in comp.itertuples():
        mae = f"   MAE {r.mae_drop:.3f}" if not np.isnan(r.mae_drop) else ""
        p = f"  p={r.p_value:.1e}" if not np.isnan(r.p_value) else ""
        print(f"  {r.method:42s} {r.spearman:+.3f}  [{r.ci_low:+.3f}, {r.ci_high:+.3f}]{p}{mae}")

    print("\nDominant feature per held-out batch (KS weights):")
    print(ho.pivot(index="corruption", columns="severity",
                   values="dominant_feature_ks").to_string())
    print(f"\nWrote {HELDOUT_CSV.name}, {COMPARE_CSV.name}")


if __name__ == "__main__":
    main()
