"""Independent check of the Stage 3 (week 13) results.

Shares no code with src/stage3_shapley.py or src/stage3_attribution.py, and imports
nothing from src/. The calibration / held-out split is read from config.py as text
(ast). The ground-truth map is read from the table in results/stage3_prereg.md.
The fits use a different solver (scipy.optimize.lsq_linear, BVLS, with the
intercept as an unbounded variable), not NNLS on centred data. The exact Shapley
values come from a different formula: the average over all 6! = 720 orderings,
not the subset-weight sum.

Checks and tolerances fixed in results/stage3_prereg.md, section 6, before any
result was seen:
  efficiency     |sum_j phi_j - (v(full) - v(empty))| <= 1e-10, every batch
  null feature   a feature with zero weight in all 32 coalitions containing it
                 has |phi| <= 1e-12 everywhere (round-off only)
  exact          the recorded phi agree with this script's exact phi within 1e-8
  permutation    10,000 random orderings, seed 0, the same for every batch; the
                 Monte Carlo estimate agrees within 4 standard errors (+1e-12)
  leakage        recorded phi agree with a calibration-only refit (within 1e-8)
                 and differ from a refit including the held-out rows by > 1e-6
Additional checks, tolerances fixed here before running:
  split          config.py, the split column and the recorded fit rows agree;
                 every recorded fit used exactly the 35 calibration rows
  fits           recorded intercepts and weights agree with this script's within 1e-8
  map            the admissible sets used in stage3_attribution.csv equal the
                 pre-registered table
  attribution    factor, margin and outcome recomputed from the recorded phi agree;
                 the argmax is unchanged when the null feature's phi is set to 0
  report         the headline counts in stage3_report.md match a recount
  combined       ATC-NE's predicted drop is the corrected one (0.9240 baseline)
  exploratory    every held-out row and the report carry the exploratory label
  static         Stage 3 code reads no .npy file and runs no model
  synthetic      a synthetic all-zero seventh feature gets phi = 0 under this game,
                 and does not under a game whose empty coalition alone has an
                 intercept (why the intercept was pre-registered)

Writes results/verify_week13.log (also printed). Exit code 1 if any check fails.

    python tools/verify_week13.py
"""
import ast
import itertools
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import lsq_linear

ROOT = Path(__file__).resolve().parent.parent
RES = ROOT / "results"
LOG = RES / "verify_week13.log"
FEATS = ["sharpness", "noise", "brightness", "contrast", "edge_density", "colourfulness"]
FAMS = ("ks", "w")

TOL_EFFICIENCY = 1e-10
TOL_NULL = 1e-12
TOL_EXACT = 1e-8
N_PERM, PERM_SEED, Z_MAX = 10_000, 0, 4.0
TOL_LEAK_SAME, TOL_LEAK_DIFFERENT = 1e-8, 1e-6
CONFIDENT = 0.25

OUT, FAILED = [], []


def say(s=""):
    print(s)
    OUT.append(s)


def check(label, ok, detail=""):
    say(f"  [{'PASS' if ok else 'FAIL'}] {label}" + (f"  ({detail})" if detail else ""))
    if not ok:
        FAILED.append(label)


def header(s):
    say()
    say(s)
    say("-" * len(s))


def config_lists():
    tree = ast.parse((ROOT / "src" / "config.py").read_text(encoding="utf-8"))
    found = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.Assign):
            for t in node.targets:
                if isinstance(t, ast.Name) and t.id in ("CALIBRATION_CORRUPTIONS", "HELDOUT_CORRUPTIONS"):
                    found[t.id] = ast.literal_eval(node.value)
    return set(found["CALIBRATION_CORRUPTIONS"]), set(found["HELDOUT_CORRUPTIONS"])


def prereg_map():
    """{type: frozenset of admissible features, or None} from the markdown table."""
    text = (RES / "stage3_prereg.md").read_text(encoding="utf-8")
    m = {}
    for line in text.splitlines():
        cells = [c.strip() for c in line.strip().strip("|").split("|")]
        if len(cells) >= 5 and cells[1] in ("calibration", "held-out"):
            adm = cells[3]
            m[cells[0]] = None if adm == "-" else frozenset(a.strip() for a in adm.split(","))
    return m


def fit_bvls(X, y, cols, intercept=True):
    """Least squares, weights >= 0, intercept unbounded; by bounded LS (BVLS)."""
    n = X.shape[1]
    w = np.zeros(n)
    if not cols:
        return (float(y.mean()) if intercept else 0.0), w
    A = X[:, cols]
    if intercept:
        A = np.column_stack([np.ones(len(y)), A])
        lb = np.r_[-np.inf, np.zeros(len(cols))]
    else:
        lb = np.zeros(len(cols))
    res = lsq_linear(A, y, bounds=(lb, np.full(A.shape[1], np.inf)), method="bvls", tol=1e-14)
    if intercept:
        w[cols] = res.x[1:]
        return float(res.x[0]), w
    w[cols] = res.x
    return 0.0, w


def game(X_fit, y_fit, X_eval, intercept_nonempty=True):
    """All 2^n fits; returns intercepts (2^n,), weights (2^n, n), values (2^n, B)."""
    n = X_fit.shape[1]
    b = np.empty(2 ** n)
    W = np.empty((2 ** n, n))
    for mask in range(2 ** n):
        cols = [j for j in range(n) if mask >> j & 1]
        b[mask], W[mask] = fit_bvls(X_fit, y_fit, cols, intercept=intercept_nonempty or not cols)
    return b, W, b[:, None] + W @ X_eval.T


def shapley_by_orderings(V, n):
    """Exact Shapley as the mean marginal contribution over all n! orderings."""
    phi = np.zeros((n, V.shape[1]))
    perms = list(itertools.permutations(range(n)))
    for p in perms:
        mask = 0
        for j in p:
            phi[j] += V[mask | 1 << j] - V[mask]
            mask |= 1 << j
    return (phi / len(perms)).T


def shapley_monte_carlo(V, n, n_perm, seed):
    rng = np.random.default_rng(seed)
    contrib = np.empty((n_perm, n, V.shape[1]))
    for k in range(n_perm):
        mask = 0
        for j in rng.permutation(n):
            contrib[k, j] = V[mask | 1 << j] - V[mask]
            mask |= 1 << j
    return contrib.mean(axis=0).T, (contrib.std(axis=0, ddof=1) / np.sqrt(n_perm)).T


def main():
    say("Week 13 verification -- tools/verify_week13.py")
    say("=" * 46)
    say("Tolerances as fixed in results/stage3_prereg.md, section 6: efficiency "
        f"{TOL_EFFICIENCY:g}, null feature {TOL_NULL:g}, exact {TOL_EXACT:g}, permutation "
        f"{N_PERM:,} orderings (seed {PERM_SEED}) within {Z_MAX:g} SE, leakage same "
        f"<= {TOL_LEAK_SAME:g} / different > {TOL_LEAK_DIFFERENT:g}.")

    drift = pd.read_csv(RES / "stage2_drift.csv", keep_default_na=False)
    sh = pd.read_csv(RES / "stage3_shapley.csv", keep_default_na=False)
    coal = pd.read_csv(RES / "stage3_coalitions.csv")
    att = pd.read_csv(RES / "stage3_attribution.csv", keep_default_na=False)
    comb = pd.read_csv(RES / "stage3_combined.csv", keep_default_na=False)
    atc = pd.read_csv(RES / "stage2_atc.csv")
    report = (RES / "stage3_report.md").read_text(encoding="utf-8")
    cal_set, ho_set = config_lists()
    keys = ["corruption", "severity"]

    # ------------------------------------------------------------------ split
    header("S  Split and fitting rows")
    corrupted = drift[drift.corruption != "clean"]
    check("config.py lists are disjoint and cover all 19 types",
          not cal_set & ho_set and len(cal_set | ho_set) == 19 == corrupted.corruption.nunique())
    check("split column of stage2_drift.csv agrees with config.py",
          all((s == "calibration") == (t in cal_set) for t, s in zip(corrupted.corruption, corrupted.split)))
    check("every recorded fit used 35 rows", (coal.n_fit_rows == 35).all(),
          f"{coal.n_fit_rows.unique().tolist()}")
    check("every recorded fit used exactly the calibration types",
          all(set(s.split(";")) == cal_set for s in coal.fit_types), f"{len(coal)} fits")
    check("128 recorded fits: 64 per family, every mask once",
          len(coal) == 128 and all(sorted(coal[coal.family == f]["mask"]) == list(range(64)) for f in FAMS))
    check("stage3_shapley.csv holds the 96 batches of stage2_drift.csv",
          sh[keys].sort_values(keys).reset_index(drop=True).equals(
              drift[keys].sort_values(keys).reset_index(drop=True)))

    sh = sh.set_index(keys).loc[list(map(tuple, drift[keys].to_numpy()))].reset_index()
    cal = drift[drift.corruption.isin(cal_set)]
    allc = drift[drift.corruption != "clean"]
    y_cal, y_all = cal.accuracy_drop.to_numpy(), allc.accuracy_drop.to_numpy()

    mine = {}
    for fam in FAMS:
        cols = [f"{fam}_{f}" for f in FEATS]
        X_eval = drift[cols].to_numpy()
        rec_phi = sh[[f"phi_{fam}_{f}" for f in FEATS]].to_numpy()
        rec_vfull, rec_vempty = sh[f"v_full_{fam}"].to_numpy(), sh[f"v_empty_{fam}"].to_numpy()
        c = coal[coal.family == fam].sort_values("mask")
        rec_b, rec_W = c.intercept.to_numpy(), c[[f"w_{f}" for f in FEATS]].to_numpy()

        header(f"{fam.upper()}  ({'primary' if fam == 'ks' else 'secondary'} drift family)")
        b, W, V = game(cal[cols].to_numpy(), y_cal, X_eval)
        check("fits: intercepts agree with an independent BVLS refit",
              np.abs(b - rec_b).max() <= TOL_EXACT, f"max |diff| {np.abs(b - rec_b).max():.1e}")
        check("fits: weights agree with an independent BVLS refit",
              np.abs(W - rec_W).max() <= TOL_EXACT, f"max |diff| {np.abs(W - rec_W).max():.1e}")
        check("v(empty) is the mean calibration drop",
              np.abs(rec_vempty - y_cal.mean()).max() <= TOL_EXACT, f"{y_cal.mean():.6f}")

        phi = shapley_by_orderings(V, len(FEATS))
        mine[fam] = phi
        d = np.abs(phi - rec_phi).max()
        check("exact: recorded phi = mean over all 720 orderings (independent fits)",
              d <= TOL_EXACT, f"max |diff| {d:.1e}, tolerance {TOL_EXACT:g}")

        e = np.abs(rec_phi.sum(axis=1) - (rec_vfull - rec_vempty)).max()
        check("efficiency: sum phi = v(full) - v(empty), every batch",
              e <= TOL_EFFICIENCY, f"max |diff| {e:.1e}, tolerance {TOL_EFFICIENCY:g}")
        e2 = np.abs(rec_phi.sum(axis=1) - (V[-1] - V[0])).max()
        check("efficiency against this script's own v(full) - v(empty)",
              e2 <= TOL_EXACT, f"max |diff| {e2:.1e}")

        null = [j for j in range(len(FEATS))
                if all(rec_W[m, j] == 0 for m in range(64) if m >> j & 1)]
        null_mine = [j for j in range(len(FEATS))
                     if all(abs(W[m, j]) <= 1e-12 for m in range(64) if m >> j & 1)]
        check("null features identified identically by both fits", null == null_mine,
              ", ".join(FEATS[j] for j in null) or "none")
        if null:
            for j in null:
                mx = np.abs(rec_phi[:, j]).max()
                check(f"null feature: |phi_{FEATS[j]}| <= {TOL_NULL:g} for every batch",
                      mx <= TOL_NULL, f"max |phi| {mx:.1e}; exactly 0.0 in "
                      f"{int((rec_phi[:, j] == 0).sum())} of {len(rec_phi)} batches")
        else:
            say("  [n/a ] null feature: no feature has zero weight in all 32 coalitions; "
                "vacuous on the data, see the synthetic check")

        mc, se = shapley_monte_carlo(V, len(FEATS), N_PERM, PERM_SEED)
        z = np.abs(mc - rec_phi) / np.where(se > 0, se, np.inf)
        ok = np.abs(mc - rec_phi) <= Z_MAX * se + 1e-12
        check(f"permutation sampling ({N_PERM:,} orderings, seed {PERM_SEED}) agrees "
              f"within {Z_MAX:g} SE", ok.all(),
              f"{int((~ok).sum())} of {ok.size} values outside; max |z| "
              f"{np.nanmax(np.where(np.isfinite(z), z, np.nan)):.2f}; max SE {se.max():.1e}")

        _, _, V_leak = game(allc[cols].to_numpy(), y_all, X_eval)
        phi_leak = shapley_by_orderings(V_leak, len(FEATS))
        dl = np.abs(phi_leak - rec_phi).max()
        check("leakage: recorded phi agree with the calibration-only refit",
              d <= TOL_LEAK_SAME, f"max |diff| {d:.1e}")
        check("leakage: a refit including the 60 held-out rows changes phi",
              dl > TOL_LEAK_DIFFERENT, f"max |diff| {dl:.3f}")

    # ------------------------------------------------------------ attribution
    header("A  Attribution, scoring and outputs")
    pm = prereg_map()
    check("pre-registered map covers the 19 types of config.py",
          set(pm) == cal_set | ho_set, f"{len(pm)} rows parsed")
    used = {t: (None if a == "(none)" else frozenset(a.split("+")))
            for t, a in zip(att.corruption, att.admissible)}
    check("admissible sets in stage3_attribution.csv equal the pre-registered table",
          all(used[t] == pm[t] for t in used), f"{len(used)} types")

    att_i = att.set_index(keys)
    rec_keys = list(map(tuple, drift[keys].to_numpy()))
    bad_factor = bad_margin = bad_outcome = changed_by_null = 0
    for fam in FAMS:
        phi_all = sh[[f"phi_{fam}_{f}" for f in FEATS]].to_numpy()
        cf = coal[coal.family == fam]
        masks = cf["mask"].to_numpy()
        null_j = [j for j, f in enumerate(FEATS) if (cf.loc[(masks >> j) % 2 == 1, f"w_{f}"] == 0).all()]
        for (t, s), p in zip(rec_keys, phi_all):
            if t == "clean":
                continue
            r = att_i.loc[(t, s)]
            srt = np.sort(p)[::-1]
            factor = "(tie)" if srt[0] == srt[1] else FEATS[int(np.argmax(p))]
            norm = (srt[0] - srt[1]) / np.abs(p).sum()
            adm = pm[t]
            out = "unscored" if adm is None else ("hit" if factor in adm else "miss")
            bad_factor += factor != r[f"factor_{fam}"]
            bad_margin += abs(norm - float(r[f"norm_margin_{fam}"])) > 1e-5
            bad_margin += (norm >= CONFIDENT) != (str(r[f"confident_{fam}"]) == "True")
            bad_outcome += out != r[f"outcome_{fam}"]
            q = p.copy()
            q[null_j] = 0.0
            changed_by_null += FEATS[int(np.argmax(q))] != FEATS[int(np.argmax(p))]
    check("factor = argmax phi for every batch and family", bad_factor == 0, f"{bad_factor} differ")
    check("normalised margin and 'confident' flag recomputed", bad_margin == 0, f"{bad_margin} differ")
    check("hit / miss / unscored recomputed from the pre-registered map", bad_outcome == 0,
          f"{bad_outcome} differ")
    check("argmax unchanged when the null feature's phi is set exactly to 0",
          changed_by_null == 0, f"{changed_by_null} change")

    ho = att[att.split == "heldout"]
    scor = ho[ho.outcome_ks != "unscored"]
    counts = {
        "Shapley KS": int((scor.outcome_ks == "hit").sum()),
        "week 10 KS": int((scor.baseline_outcome_ks == "hit").sum()),
        "Shapley W": int((scor.outcome_w == "hit").sum()),
        "week 10 W": int((scor.baseline_outcome_w == "hit").sum()),
    }
    say(f"  recount on {len(scor)} scorable held-out batches: "
        + ", ".join(f"{k} {v}/40" for k, v in counts.items()))
    m = re.search(r"\| KS \(primary\) \| (\d+) / 40 .*?\| (\d+) / 40", report)
    mw = re.search(r"\| Wasserstein \(secondary\) \| (\d+) / 40 .*?\| (\d+) / 40", report)
    check("report headline counts match the recount",
          bool(m and mw) and (int(m[1]), int(m[2]), int(mw[1]), int(mw[2])) == tuple(counts.values()))
    check("scorable subset is 40 batches, no-admissible 20", len(scor) == 40 and
          int((ho.outcome_ks == "unscored").sum()) == 20)

    a = comb.merge(atc[keys + ["atc_ne_accuracy", "atc_ne_pred_drop"]], on=keys, suffixes=("", "_atc"))
    check("combined: ATC-NE predicted drop equals stage2_atc.csv",
          len(a) == 60 and np.allclose(a.atc_ne_pred_drop, a.atc_ne_pred_drop_atc, atol=1e-6))
    check("combined: ATC-NE predicted drop uses the corrected 0.9240 baseline",
          np.allclose(a.atc_ne_pred_drop_atc, 0.9240 - a.atc_ne_accuracy, atol=1e-9))
    check("combined: attributed factor is Shapley-KS's",
          (comb.set_index(keys).attributed_factor == ho.set_index(keys).factor_ks.loc[
              comb.set_index(keys).index]).all())
    check("combined: ATC-NE MAE is 0.0512", round(float(a.atc_abs_error.mean()), 4) == 0.0512,
          f"{a.atc_abs_error.mean():.4f}")

    check("exploratory label on every held-out row of stage3_attribution.csv",
          ho.evidence.str.startswith("exploratory").all())
    check("exploratory label on every row of stage3_combined.csv",
          comb.evidence.str.startswith("exploratory").all())
    check("stage3_report.md carries the exploratory label",
          "EXPLORATORY, NOT CONFIRMATORY" in report)

    # ----------------------------------------------------------------- static
    header("C  Static and design checks")
    # Inspect the code, not its text: docstrings mention ".npy" to say it is not read.
    bad_modules = {"data", "model", "resnet20", "features", "torch", "cv2", "stage2_features"}
    bad_names = {"load_corruption", "load_clean", "load_labels", "CIFAR10C_DIR", "load_model",
                 "load", "memmap", "fromfile"}
    for name in ("stage3_shapley.py", "stage3_attribution.py"):
        tree = ast.parse((ROOT / "src" / name).read_text(encoding="utf-8"))
        docstrings = {id(n.body[0].value) for n in ast.walk(tree)
                      if isinstance(n, (ast.Module, ast.FunctionDef, ast.ClassDef)) and n.body
                      and isinstance(n.body[0], ast.Expr) and isinstance(n.body[0].value, ast.Constant)}
        found = set()
        for n in ast.walk(tree):
            if isinstance(n, ast.Import):
                found |= {a.name.split(".")[0] for a in n.names} & bad_modules
            elif isinstance(n, ast.ImportFrom):
                found |= {(n.module or "").split(".")[0]} & bad_modules
            elif isinstance(n, ast.Name) and n.id in bad_names:
                found.add(n.id)
            elif isinstance(n, ast.Attribute) and n.attr in bad_names:
                found.add(n.attr)
            elif (isinstance(n, ast.Constant) and isinstance(n.value, str)
                  and id(n) not in docstrings and ".npy" in n.value):
                found.add(repr(n.value))
        check(f"src/{name} reads no image data and runs no model (AST: imports, names, strings)",
              not found, ", ".join(sorted(found)) or "nothing found")
    me = Path(__file__).read_text(encoding="utf-8")
    check("this script imports nothing from src/",
          not re.search(r"^\s*(from|import)\s+(stage3|config|drift|features|data|model)\b", me, re.M))

    X7 = np.column_stack([cal[[f"ks_{f}" for f in FEATS]].to_numpy(), np.zeros(len(cal))])
    Xe7 = np.column_stack([drift[[f"ks_{f}" for f in FEATS]].to_numpy(), np.zeros(len(drift))])
    _, _, V7 = game(X7, y_cal, Xe7)
    _, _, V7bad = game(X7, y_cal, Xe7, intercept_nonempty=False)
    p7, p7bad = shapley_by_orderings(V7, 7)[:, 6], shapley_by_orderings(V7bad, 7)[:, 6]
    check("synthetic all-zero 7th feature: phi = 0 under the pre-registered game",
          np.abs(p7).max() <= TOL_NULL, f"max |phi| {np.abs(p7).max():.1e}")
    check("synthetic: a game whose empty coalition alone has an intercept credits it",
          np.abs(p7bad).max() > 1e-3, f"max |phi| {np.abs(p7bad).max():.3f}")

    say()
    if FAILED:
        say(f"VERDICT: {len(FAILED)} check(s) FAILED: " + "; ".join(FAILED))
    else:
        say("VERDICT: every check passed.")
    LOG.write_text("\n".join(OUT) + "\n", encoding="utf-8", newline="\n")
    print(f"\nwrote {LOG.relative_to(ROOT)}")
    return 1 if FAILED else 0


if __name__ == "__main__":
    sys.exit(main())
