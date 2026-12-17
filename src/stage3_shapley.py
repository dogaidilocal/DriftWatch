"""Stage 3, week 13 (step 2): exact Shapley values by coalition refitting.

Method B keeps ATC for the size of the accuracy drop and needs an attribution:
which of the six features is responsible. A Shapley value credits each feature
with its average marginal contribution over every coalition (subset) of the
others, so correlated features share credit instead of it all going to whichever
one the full fit happened to keep. That sharing is what week 10's
argmax(w_j * d_j) rule lacked. Pre-registered in results/stage3_prereg.md
(commit e9f5ba0) before this file was written.

The game. For a coalition S of the six features, NNLS is fitted on the 35
calibration batches only (7 calibration types x 5 severities), on the features in
S, predicting accuracy_drop. The weights are constrained >= 0 and the intercept
is free. The empty coalition is the intercept-only fit, which predicts the mean
calibration drop. v(S, batch) is that fit's prediction for the batch. There are
2^6 = 64 fits per drift family (KS and Wasserstein). They do not depend on the
batch, so each is fitted once and reused for every batch.

Why a free intercept, when week 10's fit had none. The empty coalition predicts
the mean. If the non-empty ones had no intercept, then
v({j}) - v(empty) = w_j * d_j - mean, and a feature with zero weight everywhere
would still be credited, breaking the null-player property. Fitting every
coalition with the same free intercept keeps the game consistent. Consequence:
v(full) is not the week 10 frozen model, and the frozen weights are not used.

NNLS with a free intercept is solved exactly by centring. For fixed w the best
intercept is mean(y) - mean(X) w. Substituting it leaves NNLS on the centred X
and y.

Exact Shapley over the full lattice, no sampling, no SHAP library:
    phi_j = sum_{S not containing j} |S|! (n - |S| - 1)! / n! * (v(S + j) - v(S))

Every one of the 64 fits uses calibration rows only. This is asserted in code:
the split is checked against config.py before anything is fitted, and every fit
checks the corruption label of every row it is given.

Reads results/stage2_drift.csv only (no images, no model, no .npy file). Writes
  results/stage3_coalitions.csv  the 128 fits: family, coalition, intercept,
                                 weights, the rows each was fitted on
  results/stage3_shapley.csv     per batch (all 96): v(empty), v(full) and the six
                                 Shapley values, for KS and for Wasserstein

    python src/stage3_shapley.py
"""
import sys
from math import factorial
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np
import pandas as pd
from scipy.optimize import nnls

from config import CALIBRATION_CORRUPTIONS, HELDOUT_CORRUPTIONS, RESULTS_DIR, SEVERITIES

FEATURES = ["sharpness", "noise", "brightness", "contrast", "edge_density", "colourfulness"]
FAMILIES = ("ks", "w")
N = len(FEATURES)
MASKS = range(2 ** N)                    # bit j set <=> FEATURES[j] is in the coalition

DRIFT_CSV = RESULTS_DIR / "stage2_drift.csv"
COALITIONS_CSV = RESULTS_DIR / "stage3_coalitions.csv"
SHAPLEY_CSV = RESULTS_DIR / "stage3_shapley.csv"

CALIBRATION = frozenset(CALIBRATION_CORRUPTIONS)
HELDOUT = frozenset(HELDOUT_CORRUPTIONS)


def members(mask):
    return [FEATURES[j] for j in range(N) if mask >> j & 1]


def fit_coalition(X, y, mask, row_types):
    """NNLS (w >= 0) with a free intercept on the features in `mask`.

    Returns (intercept, w) with w a length-N vector, zero outside the coalition.
    Refuses any row that is not a calibration corruption.
    """
    row_types = set(row_types)
    assert row_types <= CALIBRATION, f"fit given non-calibration rows: {sorted(row_types - CALIBRATION)}"
    assert not row_types & HELDOUT, f"fit given held-out rows: {sorted(row_types & HELDOUT)}"
    assert len(X) == len(y) == 5 * len(CALIBRATION), f"expected 35 calibration rows, got {len(X)}"

    w = np.zeros(N)
    cols = [j for j in range(N) if mask >> j & 1]
    if not cols:
        return float(y.mean()), w
    Xs = X[:, cols]
    xbar = Xs.mean(axis=0)
    ws, _ = nnls(Xs - xbar, y - y.mean())
    w[cols] = ws
    return float(y.mean() - xbar @ ws), w


def shapley_coefficients():
    """C[j, mask]: weight of v(mask) in phi_j, so that phi = C @ v."""
    C = np.zeros((N, 2 ** N))
    for j in range(N):
        for mask in MASKS:
            if mask >> j & 1:
                continue
            s = bin(mask).count("1")
            c = factorial(s) * factorial(N - s - 1) / factorial(N)
            C[j, mask | 1 << j] += c
            C[j, mask] -= c
    return C


def main():
    # keep_default_na=False: the clean row's split is the string "null", not missing.
    drift = pd.read_csv(DRIFT_CSV, keep_default_na=False)

    # The split column must agree with config.py before anything is fitted.
    corrupted = drift[drift.corruption != "clean"]
    expected = corrupted.corruption.map(
        lambda t: "calibration" if t in CALIBRATION else "heldout" if t in HELDOUT else "?")
    assert (expected == corrupted.split).all(), "split column of stage2_drift.csv disagrees with config.py"
    assert not CALIBRATION & HELDOUT, "config.py lists a type as both calibration and held-out"

    fit = drift[drift.split == "calibration"].sort_values(["corruption", "severity"])
    assert set(fit.corruption) == CALIBRATION, "calibration rows do not cover the calibration types"
    assert all(sorted(fit[fit.corruption == t].severity) == list(SEVERITIES) for t in CALIBRATION)
    y_fit = fit.accuracy_drop.to_numpy()
    fit_types = fit.corruption.tolist()

    C = shapley_coefficients()
    assert np.allclose(C.sum(axis=1), 0) and np.allclose(C[:, -1], 1 / N), "Shapley weights malformed"

    out = drift[["corruption", "severity", "split", "accuracy_drop"]].copy()
    coal_rows = []
    print(f"Stage 3 exact Shapley: {len(fit)} calibration batches "
          f"({', '.join(sorted(CALIBRATION))}), {2 ** N} coalitions per family\n")

    for fam in FAMILIES:
        cols = [f"{fam}_{f}" for f in FEATURES]
        X_fit = fit[cols].to_numpy()
        X_all = drift[cols].to_numpy()

        intercepts = np.empty(2 ** N)
        W = np.empty((2 ** N, N))
        for mask in MASKS:
            intercepts[mask], W[mask] = fit_coalition(X_fit, y_fit, mask, fit_types)
            coal_rows.append({
                "family": fam, "mask": mask, "size": bin(mask).count("1"),
                "coalition": "+".join(members(mask)) or "(empty)",
                "intercept": intercepts[mask],
                **{f"w_{f}": W[mask, j] for j, f in enumerate(FEATURES)},
                "n_fit_rows": len(fit_types),
                "fit_types": ";".join(sorted(set(fit_types))),
            })

        V = intercepts[:, None] + W @ X_all.T          # (64, n_batches): v(S, batch)
        phi = (C @ V).T                                 # (n_batches, 6)

        out[f"v_empty_{fam}"] = V[0]
        out[f"v_full_{fam}"] = V[-1]
        for j, f in enumerate(FEATURES):
            out[f"phi_{fam}_{f}"] = phi[:, j]

        eff = np.abs(phi.sum(axis=1) - (V[-1] - V[0])).max()
        zero_everywhere = [f for j, f in enumerate(FEATURES)
                           if all(W[m, j] == 0 for m in MASKS if m >> j & 1)]
        print(f"{fam.upper()}: full-coalition fit  intercept {intercepts[-1]:+.4f}  "
              + "  ".join(f"{f} {W[-1, j]:.4f}" for j, f in enumerate(FEATURES)))
        print(f"    v(empty) = mean calibration drop = {intercepts[0]:.4f}; "
              f"max |sum phi - (v(full) - v(empty))| = {eff:.1e}")
        print(f"    features with zero weight in every coalition containing them: "
              f"{', '.join(zero_everywhere) or 'none'}\n")

    pd.DataFrame(coal_rows).to_csv(COALITIONS_CSV, index=False, float_format="%.12g")
    out.to_csv(SHAPLEY_CSV, index=False, float_format="%.12g")
    print(f"wrote {COALITIONS_CSV.relative_to(RESULTS_DIR.parent)}  ({len(coal_rows)} fits)")
    print(f"wrote {SHAPLEY_CSV.relative_to(RESULTS_DIR.parent)}  ({len(out)} batches)")


if __name__ == "__main__":
    main()
