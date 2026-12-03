"""Stage 2, week 10 (part 1) — impact weights, fitted on calibration corruptions only.

Reads results/stage2_drift.csv and fits, by non-negative least squares,

    accuracy_drop  ~  sum_j  w_j * drift_j          (w_j >= 0, no intercept)

over the 35 calibration batches (7 calibration corruptions x 5 severities). The
fitted weights are written to results/stage2_weights.json and are frozen from
that point: stage2_evaluate.py reads them and never refits.

This script must not read, print or summarise any held-out row. It filters to the
calibration split before anything else is done with the table.

Protocol, fixed before any held-out evaluation:
  - Primary drift family: per-feature KS statistic (bounded in [0, 1], unitless).
    Secondary: per-feature Wasserstein / reference std. Both are fitted here and
    both are evaluated, but the KS result is the one the report leads with.
  - No intercept. Zero drift should predict zero accuracy loss, and the weighted
    score used for detection is then exactly weighted_score() in drift.py.
  - NNLS, not OLS: see CLAUDE.md. A negative weight would make the dominant
    feature ill-defined.
  - The clean null batch is not in the fit; it is not a calibration corruption.

Calibration-only diagnostics, printed for the record:
  - in-sample Spearman of weighted and unweighted score with accuracy_drop
  - leave-one-corruption-out (LOCO) Spearman: refit on 6 calibration corruptions,
    score the 7th, pool the out-of-fold scores. This is the calibration-side
    estimate of how the weights transfer to an unseen corruption type.

Usage:
    python src/stage2_weights.py
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np
import pandas as pd
from scipy.optimize import nnls
from scipy.stats import spearmanr

from config import CALIBRATION_CORRUPTIONS, IMAGES_PER_SEVERITY, RESULTS_DIR
from features import FEATURE_NAMES

DRIFT_CSV = RESULTS_DIR / "stage2_drift.csv"
OUT_JSON = RESULTS_DIR / "stage2_weights.json"

FAMILIES = {"ks": "unweighted_ks", "w": "unweighted_w"}   # family -> its unweighted baseline
PRIMARY = "ks"


def fit_nnls(df, family):
    X = df[[f"{family}_{f}" for f in FEATURE_NAMES]].to_numpy(float)
    y = df["accuracy_drop"].to_numpy(float)
    w, resid = nnls(X, y)
    return w, X, y


def loco_scores(cal, family):
    """Out-of-fold weighted scores: each corruption scored by weights fitted without it."""
    out = pd.Series(index=cal.index, dtype=float)
    for name in cal["corruption"].unique():
        train, test = cal[cal.corruption != name], cal[cal.corruption == name]
        w, _, _ = fit_nnls(train, family)
        out[test.index] = test[[f"{family}_{f}" for f in FEATURE_NAMES]].to_numpy(float) @ w
    return out


def main():
    df = pd.read_csv(DRIFT_CSV)
    cal = df[df["corruption"].isin(CALIBRATION_CORRUPTIONS)].copy()
    del df  # nothing below may touch held-out rows

    if set(cal["corruption"]) != set(CALIBRATION_CORRUPTIONS):
        raise SystemExit("calibration corruptions missing from the drift table")
    print(f"Calibration batches: {len(cal)} "
          f"({len(CALIBRATION_CORRUPTIONS)} corruptions x 5 severities), "
          f"K = {IMAGES_PER_SEVERITY}"
          + ("  (DW_IMAGES_PER_SEVERITY override)" if IMAGES_PER_SEVERITY != 10_000 else ""))

    result = {
        "fitted_on": sorted(CALIBRATION_CORRUPTIONS),
        "n_batches": int(len(cal)),
        "images_per_severity": IMAGES_PER_SEVERITY,
        "method": "scipy.optimize.nnls, no intercept, target = accuracy_drop",
        "primary_family": PRIMARY,
        "families": {},
    }

    for family, base_col in FAMILIES.items():
        w, X, y = fit_nnls(cal, family)
        pred = X @ w
        r2 = 1 - ((y - pred) ** 2).sum() / ((y - y.mean()) ** 2).sum()
        rho_w = spearmanr(pred, y).statistic
        rho_u = spearmanr(cal[base_col], y).statistic
        loco = loco_scores(cal, family)
        rho_loco = spearmanr(loco, y).statistic
        mae_loco = float(np.abs(loco - y).mean())

        tag = "PRIMARY" if family == PRIMARY else "secondary"
        print(f"\n[{family}]  ({tag})")
        for f, wj in zip(FEATURE_NAMES, w):
            print(f"  w_{f:15s} {wj:8.4f}")
        print(f"  in-sample R^2                 {r2:.3f}")
        print(f"  in-sample Spearman  weighted  {rho_w:+.3f}   unweighted {rho_u:+.3f}")
        print(f"  LOCO Spearman       weighted  {rho_loco:+.3f}   (MAE {mae_loco:.3f})")

        result["families"][family] = {
            "weights": {f: float(wj) for f, wj in zip(FEATURE_NAMES, w)},
            "unweighted_baseline_column": base_col,
            "calibration_diagnostics": {
                "in_sample_r2": float(r2),
                "in_sample_spearman_weighted": float(rho_w),
                "in_sample_spearman_unweighted": float(rho_u),
                "loco_spearman_weighted": float(rho_loco),
                "loco_mae_drop": mae_loco,
            },
        }

    OUT_JSON.write_text(json.dumps(result, indent=2) + "\n")
    print(f"\nWrote {OUT_JSON}")


if __name__ == "__main__":
    main()
