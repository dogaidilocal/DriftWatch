"""Week 11 diagnosis: the figures CLAUDE.md quotes to explain the week 10 result.

CLAUDE.md explains the week 10 negative result with a within-corruption Spearman,
an across-corruption Spearman and an oracle ceiling. This script computes them from
the saved results, with the definitions below, and its log is the source of record
for every one of those figures. If a quoted figure and the log disagree, the
computation is NOT to be adjusted to match: the text is corrected instead.

History. The first run (17 Dec 2026) checked the four numbers CLAUDE.md then
quoted: 0.91, 0.23, 0.573, 0.639. None was reproduced by the definitions below,
which give 0.89, 0.53, 0.606 and 0.696. 0.573 and 0.639 turned out to be the
Spearman of an NNLS least-squares fit to the held-out drops, not the maximum.
CLAUDE.md was rewritten to quote what this script computes, each figure with its
definition; QUOTED below lists them. The definitions of the four original
quantities were not changed. Two secondary rows were added to section 2 to
reproduce figures the new text quotes (see definition 2).

Reads results/ only; imports nothing from src/, runs no model, writes one file.

Inputs (read only):
  results/stage2_drift.csv     per-feature KS and Wasserstein drift for every batch,
                               and the calibration / held-out split column
  results/stage2_heldout.csv   unweighted and impact-weighted scores, and ATC-NE's
                               predicted drop (corrected 5 Dec), for the 60 held-out
                               batches
  results/stage2_comparison.csv  week 10's 60-batch Spearman values, used only to
                               check that this script reads the same data
  results/stage2_weights.json  the frozen week 10 weights, used only as one candidate
                               in the oracle search (see below)
Output:
  results/diagnosis_week11.log (the same text is printed)

Evaluation set. The 12 held-out corruption types x 5 severities = 60 batches: the
set week 10 evaluated on, the only set on which the impact-weighted score is out of
sample, and the set on which ATC-NE reached 0.988. All batches carry the
K = 2000 images-per-severity override (DW_IMAGES_PER_SEVERITY); the script reads K
from the n_batch column and says so in the log.

Definitions, fixed before anything was computed:

1. Within-corruption Spearman. For each held-out corruption type, the Spearman
   correlation between the signal and accuracy_drop over that type's five
   severities (n = 5). Then the mean over types. A type where either side is
   constant has no defined correlation; it is excluded and counted.

2. Across-corruption Spearman. The same correlation computed across types instead
   of within one: one row per type, all at severity 5, so n = 12. Severity 5 is
   where the cost of the types differs most relative to the ~1 point sampling error,
   and it is the severity at which the Stage 1 premise (the 12.1x spread) is stated.
   Holding severity fixed keeps the within-type ordering out of the across-type
   number, which pooling severities would not. Severities 1-4 are reported as a
   sensitivity check.
   Added after the first run, both secondary and labelled as such: the mean of the
   five per-severity values, and the lowest and highest per-severity value over the
   two KS scores (unweighted and weighted). CLAUDE.md quotes them to show that the
   across-type figure depends on the aggregation, which is why it quotes no single
   across-type number.

3. Oracle ceiling. The best Spearman with accuracy_drop that ANY non-negative
   linear weighting of the present six features reaches on the 60 held-out batches:
       max over w >= 0, w != 0 of  Spearman(X w, accuracy_drop)
   with X the six per-feature drift columns of one family (KS or Wasserstein).

   THE ORACLE DELIBERATELY USES THE HELD-OUT ACCURACY DROPS. It is an upper bound,
   not a method: no label-free procedure could fit it, it is never to be reported as
   a result, and it can only ever bound the method from above, never flatter it.
   The frozen week 10 weights and the uniform weights (the unweighted score, up to
   scale) are both in the candidate set, so the ceiling is never below the method
   or the baseline it bounds; the script asserts this.

   Spearman is invariant to positive scaling, so w is searched on the simplex.
   It is piecewise constant in w and has no gradient, so the search is:
     a. fixed candidates: frozen week 10 weights, uniform weights, each single
        feature, and NNLS fitted to the held-out drops (no intercept, as week 10);
     b. 200,000 random points: a uniformly random non-empty subset of features,
        Dirichlet(1) weights on it;
     c. hill climbing from the 20 best points: multiplicative perturbations of the
        weights, features switched off and on, 25 rounds of 2,000 proposals with
        the step shrinking from 1.0 to 0.05.
   No gradient optimiser is used. Two seeds (0 and 1, numpy default_rng) are run,
   each with its own random points and its own 20 hill-climbing restarts, and the
   ceiling is the better of the two; each is reported so the stability of the search
   is visible. The log prints this record in full, for the Final Report.

   Two biases, in opposite directions, both printed in the log:
     - optimistic: the weights (six, five free once scale is removed) are chosen on
       the same 60 batches they are scored on, so the ceiling overstates what even a
       label-aware fit would reach on new data. Acceptable for an upper bound.
     - conservative: a search can miss the global maximum, so the value reported is
       a lower bound on the true in-sample supremum.

   The Spearman of the NNLS fit to the held-out drops is reported in its own,
   labelled rows. It is a different quantity: NNLS minimises squared error, not rank
   disagreement, so it need not be the best Spearman, and it is not the ceiling.

Comparison with CLAUDE.md. Every figure the CLAUDE.md diagnosis quotes is listed in
QUOTED with the computed value it refers to. A quoted figure agrees if the computed
value, rounded to the decimals quoted, equals it.

    python tools/diagnosis_week11.py
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import nnls
from scipy.stats import rankdata, spearmanr

ROOT = Path(__file__).resolve().parent.parent
RES = ROOT / "results"
LOG = RES / "diagnosis_week11.log"

FEATURES = ["sharpness", "noise", "brightness", "contrast", "edge_density", "colourfulness"]
FAMILIES = [("ks", "KS"), ("w", "Wasserstein")]
SIGNALS = [
    ("unweighted_ks", "unweighted KS"),
    ("weighted_ks", "impact-weighted KS"),
    ("unweighted_w", "unweighted Wasserstein"),
    ("weighted_w", "impact-weighted Wasserstein"),
    ("atc_ne_pred_drop", "ATC-NE"),
]
ACROSS_SEVERITY = 5
SEVERITIES = (1, 2, 3, 4, 5)

SEEDS = (0, 1)
N_RANDOM = 200_000
N_STARTS = 20
ROUNDS = 25
PROPOSALS = 2_000
CHUNK = 50_000

# (what, quoted text in CLAUDE.md, key into the computed values)
QUOTED = [
    ("within, unweighted KS, mean over types", "0.908", "within_unweighted_ks"),
    ("within, weighted KS, mean over types", "0.89", "within_weighted_ks"),
    ("across, unweighted KS, mean over s1-s5", "0.23", "across_mean_unweighted_ks"),
    ("across, weighted KS, severity 5", "0.53", "across_weighted_ks"),
    ("across, KS scores, lowest per-severity value", "-0.24", "across_ks_min"),
    ("across, KS scores, highest per-severity value", "0.58", "across_ks_max"),
    ("oracle ceiling, KS", "0.606", "oracle_ks"),
    ("oracle ceiling, Wasserstein", "0.696", "oracle_w"),
    ("NNLS fit to held-out, KS (not the ceiling)", "0.573", "nnls_ks"),
    ("NNLS fit to held-out, Wasserstein (not the ceiling)", "0.639", "nnls_w"),
    ("ATC-NE, 60 held-out batches", "0.988", "atc_ne_60"),
]

LINES = []


def say(text=""):
    print(text)
    LINES.append(text)


def header(text):
    say()
    say(text)
    say("-" * len(text))


def rank_corr(a, b):
    """Spearman: Pearson on average-tie ranks. NaN when either side is constant."""
    ra, rb = rankdata(a), rankdata(b)
    if ra.std() == 0 or rb.std() == 0:
        return float("nan")
    return float(np.corrcoef(ra, rb)[0, 1])


def spearman_rows(S, ry):
    """Spearman of every row of S against the fixed ranks ry. -inf for a constant row."""
    out = np.empty(S.shape[0])
    ryc = ry - ry.mean()
    ny = np.linalg.norm(ryc)
    for i in range(0, S.shape[0], CHUNK):
        R = rankdata(S[i:i + CHUNK], axis=1)
        R -= R.mean(axis=1, keepdims=True)
        n = np.linalg.norm(R, axis=1)
        with np.errstate(invalid="ignore", divide="ignore"):
            r = (R @ ryc) / (n * ny)
        r[n == 0] = -np.inf
        out[i:i + CHUNK] = r
    return out


def oracle_search(X, y, fixed, seed):
    """Best Spearman over w >= 0 on the simplex; see the module docstring."""
    rng = np.random.default_rng(seed)
    ry = rankdata(y)
    J = X.shape[1]

    codes = rng.integers(1, 2 ** J, size=N_RANDOM)
    mask = ((codes[:, None] >> np.arange(J)) & 1).astype(bool)
    W = rng.dirichlet(np.ones(J), size=N_RANDOM) * mask
    W = np.vstack([fixed, W])
    W /= W.sum(axis=1, keepdims=True)
    rho = spearman_rows(W @ X.T, ry)
    n_eval = len(W)
    random_best = float(rho.max())

    best_w, best_rho = W[int(np.argmax(rho))], random_best
    for start in np.argsort(-rho)[:N_STARTS]:
        w, r = W[start].copy(), rho[start]
        for k in range(ROUNDS):
            sigma = 0.05 ** (k / (ROUNDS - 1))
            P = w * np.exp(sigma * rng.standard_normal((PROPOSALS, J)))
            P[rng.random((PROPOSALS, J)) < 0.1] = 0.0
            revive = (w == 0) & (rng.random((PROPOSALS, J)) < 0.1)
            P[revive] = rng.random(int(revive.sum())) * sigma * w.max()
            P = P[P.sum(axis=1) > 0]
            P /= P.sum(axis=1, keepdims=True)
            pr = spearman_rows(P @ X.T, ry)
            n_eval += len(P)
            j = int(np.argmax(pr))
            if pr[j] >= r:
                w, r = P[j], pr[j]
        if r > best_rho:
            best_w, best_rho = w, r
    return best_w, float(best_rho), random_best, n_eval


def main():
    drift = pd.read_csv(RES / "stage2_drift.csv")
    ho = pd.read_csv(RES / "stage2_heldout.csv")
    comp = pd.read_csv(RES / "stage2_comparison.csv")
    frozen = json.loads((RES / "stage2_weights.json").read_text())["families"]

    keys = ["corruption", "severity"]
    d = drift[drift.split == "heldout"].sort_values(keys).reset_index(drop=True)
    h = ho.sort_values(keys).reset_index(drop=True)
    types = sorted(d.corruption.unique())
    K = sorted(drift.n_batch.unique())

    say("Week 11 diagnosis -- tools/diagnosis_week11.py")
    say("=" * 47)
    say(f"Evaluation set: {len(types)} held-out corruption types x 5 severities = {len(d)} batches.")
    say(f"Images per severity block K = {', '.join(map(str, K))} "
        "(DW_IMAGES_PER_SEVERITY override, not the full 10,000).")
    say("Sampling error is about one percentage point; differences of that order are not real.")

    # ---------------------------------------------------------------- checks
    header("0  Input consistency")
    problems = []

    def check(label, ok, detail=""):
        say(f"  [{'ok' if ok else 'FAIL'}] {label}" + (f"  ({detail})" if detail else ""))
        if not ok:
            problems.append(label)

    check("12 held-out types, each with severities 1-5",
          len(types) == 12 and all(sorted(d[d.corruption == t].severity) == list(SEVERITIES)
                                   for t in types))
    check("stage2_drift and stage2_heldout list the same batches",
          d[keys].equals(h[keys]))
    check("both files give the same accuracy_drop",
          np.allclose(d.accuracy_drop, h.accuracy_drop, atol=1e-9))
    for fam, name in FAMILIES:
        X = d[[f"{fam}_{f}" for f in FEATURES]].to_numpy()
        w = np.array([frozen[fam]["weights"][f] for f in FEATURES])
        du = np.abs(X.mean(axis=1) - h[f"unweighted_{fam}"]).max()
        dw = np.abs(X @ w - h[f"weighted_{fam}"]).max()
        check(f"{name}: mean of the six columns reproduces unweighted_{fam}",
              np.allclose(X.mean(axis=1), h[f"unweighted_{fam}"], rtol=1e-5, atol=1e-6),
              f"max |diff| {du:.1e}")
        check(f"{name}: frozen weights reproduce weighted_{fam}",
              np.allclose(X @ w, h[f"weighted_{fam}"], rtol=1e-5, atol=1e-6),
              f"max |diff| {dw:.1e}")
    for col, _ in SIGNALS:
        mine = rank_corr(h[col], h.accuracy_drop)
        stored = float(comp.loc[comp.column == col, "spearman"].iloc[0])
        check(f"60-batch Spearman of {col} matches stage2_comparison.csv",
              abs(mine - stored) < 5e-6, f"{mine:.6f} vs {stored:.6f}")
    if problems:
        say()
        say(f"STOP: {len(problems)} input check(s) failed; nothing below would be trustworthy.")
        return finish(1)

    computed = {}

    # ------------------------------------------------------- within-corruption
    header("1  Within-corruption Spearman (per type, over its 5 severities; n = 5)")
    say("  " + f"{'corruption':<20}" + "".join(f"{c:>18}" for c, _ in SIGNALS))
    per_type = {c: [] for c, _ in SIGNALS}
    for t in types:
        g = h[h.corruption == t].sort_values("severity")
        row = []
        for c, _ in SIGNALS:
            r = rank_corr(g[c], g.accuracy_drop)
            per_type[c].append(r)
            row.append("undefined" if np.isnan(r) else f"{r:.2f}")
        say("  " + f"{t:<20}" + "".join(f"{v:>18}" for v in row))
    say()
    say(f"  {'signal':<30}{'mean':>8}{'min':>8}{'rho = 1':>9}{'undefined':>11}")
    for c, label in SIGNALS:
        v = np.array(per_type[c])
        ok = v[~np.isnan(v)]
        computed[f"within_{c}"] = float(ok.mean())
        say(f"  {label:<30}{ok.mean():>8.4f}{ok.min():>8.2f}"
            f"{int(np.isclose(ok, 1).sum()):>6} /{len(ok):>2}{int(np.isnan(v).sum()):>11}")

    # ------------------------------------------------------- across-corruption
    header(f"2  Across-corruption Spearman (one row per type at a fixed severity; n = {len(types)})")
    say(f"  Primary: severity {ACROSS_SEVERITY}. Severities 1-4 are a sensitivity check; the mean")
    say("  over s1-s5 is a secondary aggregation, added after the first run (see docstring).")
    say("  " + f"{'signal':<30}" + "".join(f"{'s' + str(s) + ('*' if s == ACROSS_SEVERITY else ''):>9}"
                                         for s in SEVERITIES) + f"{'mean s1-5':>11}{'p (s5)':>9}")
    per_sev = {}
    for c, label in SIGNALS:
        vals = []
        for s in SEVERITIES:
            g = h[h.severity == s]
            vals.append(rank_corr(g[c], g.accuracy_drop))
        per_sev[c] = vals
        g5 = h[h.severity == ACROSS_SEVERITY]
        p5 = spearmanr(g5[c], g5.accuracy_drop).pvalue
        computed[f"across_{c}"] = vals[SEVERITIES.index(ACROSS_SEVERITY)]
        computed[f"across_mean_{c}"] = float(np.mean(vals))
        say("  " + f"{label:<30}" + "".join(f"{v:>9.3f}" for v in vals)
            + f"{np.mean(vals):>11.3f}{p5:>9.3f}")
    say(f"  * primary. With n = {len(types)} a single Spearman is noisy; the p-value is shown for scale.")
    ks_vals = per_sev["unweighted_ks"] + per_sev["weighted_ks"]
    computed["across_ks_min"], computed["across_ks_max"] = min(ks_vals), max(ks_vals)
    say(f"  Span of the per-severity values over the two KS scores (unweighted and weighted):")
    say(f"  {min(ks_vals):.3f} to {max(ks_vals):.3f}  (secondary; shows the across-type figure "
        "depends on the aggregation)")

    # ------------------------------------------------------------------ oracle
    header("3  Oracle ceiling -- USES HELD-OUT LABELS; an upper bound, NOT a result")
    say("  The weights below are fitted with access to the held-out accuracy drops.")
    say("  No label-free method could obtain them. The number bounds the method from")
    say("  above and can never flatter it: the frozen week 10 weights and the uniform")
    say("  weights are both candidates, so the ceiling is at least what each of them reaches.")
    J = len(FEATURES)
    say()
    say("  How the maximum was found (record for the Final Report):")
    say("    objective        Spearman(X w, accuracy_drop) over the 60 held-out batches,")
    say("                     w >= 0, w scaled to sum to 1; X = the six per-feature drift columns")
    say(f"    free parameters  {J} weights, {J - 1} once scale is removed (Spearman ignores scale)")
    say("    method           derivative-free search, no gradient optimiser: Spearman is")
    say("                     piecewise constant in w")
    say("    stage a          fixed candidates: frozen week 10 weights, uniform weights,")
    say(f"                     each of the {J} single features, NNLS fit to the held-out drops")
    say(f"    stage b          {N_RANDOM:,} random points: a uniformly random non-empty subset")
    say("                     of the features, Dirichlet(1) weights on it")
    say(f"    stage c          hill climbing, {N_STARTS} restarts per seed from the {N_STARTS} best points")
    say(f"                     of a + b; {ROUNDS} rounds x {PROPOSALS:,} proposals each; step size")
    say("                     1.0 -> 0.05 geometric (multiplicative log-normal); each feature")
    say("                     switched off w.p. 0.1, each zero feature revived w.p. 0.1;")
    say("                     a proposal is accepted if it is not worse")
    say(f"    seeds            {', '.join(map(str, SEEDS))} (numpy default_rng), each a full a + b + c "
        "run; ceiling = the better")
    say("  Biases, in opposite directions:")
    say(f"    optimistic       the {J - 1} free weights are chosen on the same 60 batches they are")
    say("                     scored on, so the ceiling overstates what even a label-aware fit")
    say("                     would reach on new data. Acceptable for an upper bound.")
    say("    conservative     a search can miss the global maximum, so each ceiling is a lower")
    say("                     bound on the true in-sample supremum.")
    atc = rank_corr(h.atc_ne_pred_drop, h.accuracy_drop)
    computed["atc_ne_60"] = atc
    y = h.accuracy_drop.to_numpy()
    for fam, name in FAMILIES:
        X = d[[f"{fam}_{f}" for f in FEATURES]].to_numpy()
        w_frozen = np.array([frozen[fam]["weights"][f] for f in FEATURES])
        w_nnls, _ = nnls(X, y)
        fixed = np.vstack([w_frozen, np.ones(J), np.eye(J), w_nnls])
        fixed = fixed[fixed.sum(axis=1) > 0]

        say()
        say(f"  {name}")
        say(f"    stage a: {len(fixed)} fixed candidates")
        runs = []
        for seed in SEEDS:
            w, r, r_random, n_eval = oracle_search(X, y, fixed, seed)
            runs.append((r, w))
            say(f"    seed {seed}: ceiling {r:.4f}  (best point of stages a + b {r_random:.4f}, "
                f"hill climbing added {r - r_random:+.4f}; {n_eval:,} weightings evaluated)")
        ceiling, w_best = max(runs, key=lambda t: t[0])
        computed[f"oracle_{fam}"] = ceiling

        method = rank_corr(h[f"weighted_{fam}"], y)
        base = rank_corr(h[f"unweighted_{fam}"], y)
        singles = [rank_corr(X[:, j], y) for j in range(J)]
        r_nnls = rank_corr(X @ w_nnls, y) if w_nnls.sum() > 0 else float("nan")
        computed[f"nnls_{fam}"] = r_nnls
        assert ceiling >= method - 1e-9 and ceiling >= base - 1e-9, "ceiling below a candidate"

        say(f"    ORACLE CEILING (best of both seeds)   {ceiling:.4f}")
        say(f"      weights at the ceiling (sum to 1)   "
            + ", ".join(f"{f} {v:.3f}" for f, v in zip(FEATURES, w_best) if v > 5e-4))
        say(f"    NNLS least-squares fit to held-out    {r_nnls:.4f}   "
            "(separate quantity, NOT the ceiling:")
        say("                                                   least squares does not maximise Spearman)")
        nz = w_nnls / w_nnls.sum() if w_nnls.sum() > 0 else w_nnls
        say(f"      NNLS weights (scaled to sum to 1)   "
            + ", ".join(f"{f} {v:.3f}" for f, v in zip(FEATURES, nz) if v > 5e-4))
        say(f"    best single feature                   {max(singles):.4f}   "
            f"({FEATURES[int(np.argmax(singles))]})")
        say(f"    week 10 impact-weighted (frozen)      {method:.4f}")
        say(f"    week 10 unweighted                    {base:.4f}")
        say(f"    ATC-NE, for comparison                {atc:.4f}   gap to ceiling {atc - ceiling:+.4f}")

    # -------------------------------------------------------------- comparison
    header("4  Comparison with the numbers quoted in CLAUDE.md")
    say(f"  {'quantity':<52}{'quoted':>8}{'computed':>11}{'rounded':>9}   status")
    differ = []
    for what, quoted, key in QUOTED:
        decimals = len(quoted.split(".")[1])
        value = computed[key]
        rounded = f"{value:.{decimals}f}"
        ok = rounded == quoted
        if not ok:
            differ.append(what)
        say(f"  {what:<52}{quoted:>8}{value:>11.4f}{rounded:>9}   {'agrees' if ok else 'DIFFERS'}")
    say()
    if differ:
        say(f"VERDICT: DISCREPANCY -- {len(differ)} of {len(QUOTED)} quoted figures are not reproduced")
        say("by the definitions above. The computation has not been adjusted to match.")
        say("The text in CLAUDE.md has to be corrected, explicitly.")
    else:
        say(f"VERDICT: all {len(QUOTED)} figures quoted in CLAUDE.md are reproduced by the definitions above.")
    say("The oracle rows use held-out labels: an upper bound, never a result.")
    return finish(0)


def finish(code):
    LOG.write_text("\n".join(LINES) + "\n", encoding="utf-8", newline="\n")
    print(f"\nwrote {LOG.relative_to(ROOT)}")
    return code


if __name__ == "__main__":
    sys.exit(main())
