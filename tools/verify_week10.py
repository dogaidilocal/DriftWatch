"""Independent check of the week 10 numbers.

Recomputes every number week 10 reported, from the saved CSVs, without importing
or copying anything from src/stage2_weights.py or src/stage2_evaluate.py, and
compares each with what those scripts wrote. It reruns no experiment, changes no
setting and writes no file.

Inputs (read only):
  results/stage1_accuracy.csv, stage2_drift.csv, stage2_heldout.csv,
  stage2_comparison.csv                       -- all numbers
  src/config.py                               -- parsed as text (ast), not imported:
                                                 the split lists and SEED live only there
  src/stage2_evaluate.py                      -- parsed as text (ast), not imported:
                                                 what data ATC is calibrated on is
                                                 recorded nowhere else

How each quantity is recomputed:
  NNLS      exhaustive search over all 2^6 feature subsets: ordinary least squares
            on each subset, keep solutions with every coefficient >= 0, take the
            smallest residual. That minimum is the NNLS optimum (the optimum is the
            OLS fit on its own support, and every kept candidate is feasible).
            Cross-checked against scipy's bounded least squares (BVLS) and against
            the KKT conditions. The original used scipy.optimize.nnls.
  Spearman  own average-tie ranking, Pearson on the ranks. p-value from the
            Student t tail through the regularised incomplete beta function.
  Bootstrap the stated protocol: resample corruption types with replacement,
            10,000 resamples, percentile interval, seed = config.SEED. Agreement to
            1e-6 needs the same random draws, so the draws come from the same
            generator and seed; the resampling, ranking and percentile code is
            written here. A second seed shows how much of each interval is Monte
            Carlo noise.
  ATC       needs the model, so its predictions are not recomputed. They are
            re-correlated, checked for internal consistency, and the data used to
            calibrate them is checked statically in the source.

Tolerance: 1e-6 absolute. The CSVs store 6 significant digits (%.6g), so a value
above 1 loses up to 5e-6 to the file's own rounding. Every difference is therefore
classified as
    ok     |diff| <= 1e-6
    ok*    |diff| >  1e-6, but within half a unit of the stored 6th significant digit
           (explained by the file's rounding alone)
    DIFF   neither
and both counts are reported.

Usage:
    python tools/verify_week10.py          # no environment variable needed
Exit code 0 if every comparison and check passes, 1 otherwise.
"""
import ast
import sys
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import lsq_linear
from scipy.special import betainc

ROOT = Path(__file__).resolve().parent.parent
RES = ROOT / "results"
CONFIG_PY = ROOT / "src" / "config.py"
EVALUATE_PY = ROOT / "src" / "stage2_evaluate.py"

TOL = 1e-6
N_BOOT = 10_000            # the number of resamples the evaluation protocol states
ALT_SEED = 20261205        # second seed, for the Monte Carlo sensitivity of the CIs
FAMILIES = ("ks", "w")

FAILURES = []              # (section, message)
RECORDS = []               # (file, key, field, stored, recomputed, absdiff, status)


# ---------------------------------------------------------------- reporting --

def header(title):
    print(f"\n{'=' * 78}\n{title}\n{'=' * 78}")


def check(section, condition, message):
    print(f"  {'ok  ' if condition else 'FAIL'}  {message}")
    if not condition:
        FAILURES.append((section, message))
    return condition


def half_unit_6sig(x):
    x = abs(float(x))
    return 0.0 if x == 0 else 0.5 * 10.0 ** (np.floor(np.log10(x)) - 5)


def classify(stored, mine):
    s_nan, m_nan = pd.isna(stored), pd.isna(mine)
    if s_nan and m_nan:
        return 0.0, "ok"
    if s_nan or m_nan:
        return np.nan, "DIFF"
    d = abs(float(mine) - float(stored))
    if d <= TOL:
        return d, "ok"
    if d <= half_unit_6sig(stored) * (1 + 1e-9):
        return d, "ok*"
    return d, "DIFF"


def record(file, key, field, stored, mine, input_bound=None):
    """input_bound: largest difference the rounding of the *inputs* can produce,
    for values recomputed from 6-digit CSV inputs while the stored value was
    computed from unrounded ones. A DIFF within it is reported as ok**."""
    d, status = classify(stored, mine)
    if status == "DIFF" and input_bound is not None and d <= input_bound * (1 + 1e-9):
        status = "ok**"
    RECORDS.append((file, key, field, stored, mine, d, status))
    return status


# ------------------------------------------------------------------ inputs --

def read_csv(name):
    # keep_default_na=False: the null batch's split is the literal string "null",
    # which pandas would otherwise silently turn into NaN.
    return pd.read_csv(RES / name, keep_default_na=False, na_values=[""])


def config_literals(names):
    """Values of top-level literal assignments in config.py, without importing it."""
    tree = ast.parse(CONFIG_PY.read_text(encoding="utf-8"))
    out, mutated = {}, []
    for node in ast.walk(tree):
        if isinstance(node, ast.Assign) and node in tree.body:
            for t in node.targets:
                if isinstance(t, ast.Name) and t.id in names:
                    out[t.id] = ast.literal_eval(node.value)
        if isinstance(node, ast.AugAssign) and isinstance(node.target, ast.Name) \
                and node.target.id in names:
            mutated.append(node.target.id)
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) \
                and isinstance(node.func.value, ast.Name) and node.func.value.id in names \
                and node.func.attr in ("append", "extend", "insert", "remove", "pop", "clear"):
            mutated.append(node.func.value.id)
    missing = set(names) - set(out)
    if missing:
        raise SystemExit(f"config.py has no literal assignment for {sorted(missing)}")
    return out, mutated


# ------------------------------------------------------------------- maths --

def nnls_by_enumeration(X, y):
    """Exact NNLS for few columns: best non-negative OLS fit over all supports."""
    n = X.shape[1]
    best_w, best_rss = np.zeros(n), float(y @ y)
    for k in range(1, n + 1):
        for support in combinations(range(n), k):
            cols = list(support)
            coef, *_ = np.linalg.lstsq(X[:, cols], y, rcond=None)
            if (coef < 0).any():
                continue
            w = np.zeros(n)
            w[cols] = coef
            r = y - X @ w
            rss = float(r @ r)
            if rss < best_rss - 1e-15:
                best_w, best_rss = w, rss
    return best_w, best_rss


def kkt_violation(X, y, w):
    """Largest violation of the NNLS optimality conditions (0 at the optimum).

    gradient g = X^T (Xw - y); need g_j = 0 where w_j > 0 and g_j >= 0 where w_j = 0.
    """
    g = X.T @ (X @ w - y)
    active = w > 1e-12
    v_active = np.abs(g[active]).max() if active.any() else 0.0
    v_bound = np.clip(-g[~active], 0, None).max() if (~active).any() else 0.0
    return float(max(v_active, v_bound))


def avg_ranks(x):
    """1-based ranks; tied values share the mean of the ranks they occupy."""
    _, inverse, counts = np.unique(np.asarray(x, float), return_inverse=True,
                                   return_counts=True)
    last = np.cumsum(counts)
    return (last - (counts - 1) / 2.0)[inverse]


def pearson(a, b):
    a = a - a.mean()
    b = b - b.mean()
    den = np.sqrt((a @ a) * (b @ b))
    return np.nan if den == 0 else float(a @ b / den)


def spearman(x, y):
    return pearson(avg_ranks(x), avg_ranks(y))


def spearman_p(r, n):
    """Two-sided p-value of the t-approximation, df = n - 2."""
    if np.isnan(r):
        return np.nan
    if abs(r) >= 1:
        return 0.0
    df = n - 2
    t2 = r * r * df / (1 - r * r)
    return float(betainc(df / 2.0, 0.5, df / (df + t2)))


def cluster_bootstrap_rhos(table, score_cols, target_col, seed):
    """Spearman of each score column per resample; clusters = corruption types."""
    names = np.array(sorted(table["corruption"].unique()))
    rows_of = {n: np.flatnonzero(table["corruption"].to_numpy() == n) for n in names}
    y = table[target_col].to_numpy(float)
    S = {c: table[c].to_numpy(float) for c in score_cols}
    rng = np.random.default_rng(seed)
    out = {c: np.empty(N_BOOT) for c in score_cols}
    for b in range(N_BOOT):
        drawn = names[rng.integers(0, len(names), size=len(names))]
        idx = np.concatenate([rows_of[n] for n in drawn])
        ry = avg_ranks(y[idx])
        for c in score_cols:
            out[c][b] = pearson(avg_ranks(S[c][idx]), ry)
    return out


def percentile_ci(values):
    v = values[~np.isnan(values)]
    return np.percentile(v, [2.5, 97.5]), int(np.isnan(values).sum())


# --------------------------------------------- ATC calibration, statically --

def bound_names(target):
    if isinstance(target, ast.Name):
        return [target.id]
    if isinstance(target, (ast.Tuple, ast.List)):
        return [n for e in target.elts for n in bound_names(e)]
    if isinstance(target, (ast.Subscript, ast.Attribute)):   # x[i] = v mutates x
        base = target.value
        while isinstance(base, (ast.Subscript, ast.Attribute)):
            base = base.value
        return [base.id] if isinstance(base, ast.Name) else []
    if isinstance(target, ast.Starred):
        return bound_names(target.value)
    return []


def loaded_names(node):
    """Names read by an expression, minus names its own comprehensions bind."""
    local = {n for comp in ast.walk(node) if isinstance(comp, ast.comprehension)
             for n in bound_names(comp.target)}
    return {n.id for n in ast.walk(node)
            if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Load)} - local


def global_names(fn):
    """Names a function reads from outside itself: not parameters, not its locals."""
    a = fn.args
    params = {x.arg for x in a.posonlyargs + a.args + a.kwonlyargs}
    params |= {x.arg for x in (a.vararg, a.kwarg) if x is not None}
    local = {n.id for n in ast.walk(fn) if isinstance(n, ast.Name)
             and isinstance(n.ctx, ast.Store)}
    return loaded_names(fn) - params - local


def atc_calibration_check():
    section = "C3 ATC calibration"
    header("C3  Was held-out data used to calibrate ATC?  (static check of "
           "src/stage2_evaluate.py)")
    tree = ast.parse(EVALUATE_PY.read_text(encoding="utf-8"))
    funcs = {n.name: n for n in tree.body if isinstance(n, ast.FunctionDef)}
    main = funcs.get("main")
    if main is None:
        check(section, False, "no main() in stage2_evaluate.py")
        return

    bindings = []   # (line, name, value expression, statement)
    for node in ast.walk(main):
        if isinstance(node, ast.Assign):
            for t in node.targets:
                bindings += [(node.lineno, n, node.value, node) for n in bound_names(t)]
        elif isinstance(node, (ast.AugAssign, ast.AnnAssign)) and node.value is not None:
            bindings += [(node.lineno, n, node.value, node) for n in bound_names(node.target)]
        elif isinstance(node, ast.For):
            bindings += [(node.lineno, n, node.iter, node) for n in bound_names(node.target)]

    def bindings_of(name, before=None):
        return [b for b in bindings if b[1] == name and (before is None or b[0] < before)]

    # What the per-batch ATC prediction uses from the calibration step.
    targets = ["T", "thresholds", "ref_acc"]
    for t in targets:
        check(section, len(bindings_of(t)) == 1,
              f"{t} is assigned exactly once in main() "
              f"(found {len(bindings_of(t))}; more would allow a refit per batch)")

    # Backward slice: every assignment the three targets depend on, transitively.
    in_slice, work = {}, [(t, None) for t in targets]
    while work:
        name, before = work.pop()
        for line, n, value, stmt in bindings_of(name, before):
            if (line, n) in in_slice:
                continue
            in_slice[(line, n)] = (value, stmt)
            work += [(dep, line) for dep in loaded_names(value)]

    stmts = sorted({id(s): s for _, s in in_slice.values()}.values(), key=lambda s: s.lineno)
    print("  Statements the ATC threshold, temperature and reference accuracy depend on:")
    for s in stmts:
        text = ast.unparse(s) if not isinstance(s, ast.For) else \
            f"for {ast.unparse(s.target)} in {ast.unparse(s.iter)}: ..."
        print(f"    line {s.lineno:4d}: {text}")

    exprs = [v for v, _ in in_slice.values()]

    # Local functions reached from the slice, followed transitively.
    called_local, frontier = set(), [e for e in exprs]
    while frontier:
        e = frontier.pop()
        for c in ast.walk(e):
            if isinstance(c, ast.Call) and isinstance(c.func, ast.Name) \
                    and c.func.id in funcs and c.func.id != "main" \
                    and c.func.id not in called_local:
                called_local.add(c.func.id)
                frontier.append(funcs[c.func.id])
    print(f"  Local functions reached: {', '.join(sorted(called_local)) or 'none'}")

    all_nodes = exprs + [funcs[f] for f in called_local]
    names_used = set().union(*(loaded_names(e) for e in exprs),
                             *(global_names(funcs[f]) for f in called_local))
    calls = sorted({ast.unparse(c.func) for n in all_nodes for c in ast.walk(n)
                    if isinstance(c, ast.Call)})
    print(f"  Calls in the slice: {', '.join(calls)}")

    loaders = {c for c in calls if c.split(".")[-1].startswith("load_")}
    check(section, loaders <= {"load_clean", "load_model"},
          f"only clean data and the model are loaded (loaders: {sorted(loaders)})")
    forbidden = {"load_corruption", "read_csv", "HELDOUT_CORRUPTIONS",
                 "CALIBRATION_CORRUPTIONS", "DRIFT_CSV", "HELDOUT_CSV", "ATC_CSV",
                 "STAGE1_CSV", "imgs", "labels", "logits", "batches", "drift", "ho", "s1"}
    hit = sorted((names_used | {c.split(".")[-1] for c in calls}) & forbidden)
    check(section, not hit,
          f"no corrupted images, labels, split lists or result tables reach the "
          f"calibration (found: {hit or 'none'})")

    slices = sorted({ast.unparse(n.slice) for e in exprs for n in ast.walk(e)
                     if isinstance(n, ast.Subscript) and isinstance(n.value, ast.Name)
                     and n.value.id in ("clean_imgs", "clean_labels")})
    check(section, slices == ["K:"],
          f"clean images/labels enter calibration only as [K:], disjoint from the "
          f"[0, K) images every batch is built from (slices used: {slices})")

    first_corrupt = min((n.lineno for n in ast.walk(main) if isinstance(n, ast.Call)
                         and ast.unparse(n.func) == "load_corruption"), default=None)
    last_target = max(bindings_of(t)[0][0] for t in targets if bindings_of(t))
    check(section, first_corrupt is not None and last_target < first_corrupt,
          f"calibration finishes (line {last_target}) before the first corrupted batch "
          f"is loaded (line {first_corrupt})")

    for fn in ("fit_temperature", "atc_threshold"):
        n_calls = sum(1 for n in ast.walk(main) if isinstance(n, ast.Call)
                      and isinstance(n.func, ast.Name) and n.func.id == fn)
        n_comp = sum(1 for n in ast.walk(main) if isinstance(n, (ast.DictComp, ast.ListComp))
                     and any(isinstance(c, ast.Call) and isinstance(c.func, ast.Name)
                             and c.func.id == fn for c in ast.walk(n)))
        check(section, n_calls == 1,
              f"{fn}() is called at exactly one place in main() (found {n_calls}"
              f"{', inside one comprehension over the score types' if n_comp else ''})")

    k_line = [ast.unparse(n) for n in tree.body if isinstance(n, ast.Assign)
              and any(isinstance(t, ast.Name) and t.id == "K" for t in n.targets)]
    print(f"  Module-level K: {k_line}")


# -------------------------------------------------------------------- main --

def main():
    s1 = read_csv("stage1_accuracy.csv")
    drift = read_csv("stage2_drift.csv")
    ho_saved = read_csv("stage2_heldout.csv")
    comp_saved = read_csv("stage2_comparison.csv")
    cfg, mutated = config_literals(["CALIBRATION_CORRUPTIONS", "HELDOUT_CORRUPTIONS", "SEED"])
    cal_list, ho_list, seed = (cfg["CALIBRATION_CORRUPTIONS"], cfg["HELDOUT_CORRUPTIONS"],
                               cfg["SEED"])
    feats = [c[3:] for c in drift.columns if c.startswith("ks_")]
    if feats != [c[2:] for c in drift.columns if c.startswith("w_")]:
        raise SystemExit("ks_* and w_* columns name different features")

    # ---- C1: split ---------------------------------------------------------
    sec = "C1 split"
    header("C1  Are the calibration and held-out corruption lists disjoint?")
    print(f"  calibration ({len(cal_list)}): {', '.join(cal_list)}")
    print(f"  held-out    ({len(ho_list)}): {', '.join(ho_list)}")
    inter = sorted(set(cal_list) & set(ho_list))
    check(sec, not inter, f"intersection of the two lists is empty (found: {inter or 'none'})")
    check(sec, len(set(cal_list)) == len(cal_list) and len(set(ho_list)) == len(ho_list),
          "no corruption is listed twice within a list")
    check(sec, not mutated, f"config.py never modifies the lists after defining them "
                            f"(found: {mutated or 'none'})")
    on_disk = set(drift["corruption"]) - {"clean"}
    check(sec, on_disk == set(cal_list) | set(ho_list),
          f"every corruption in stage2_drift.csv is in exactly one list "
          f"(unassigned: {sorted(on_disk - set(cal_list) - set(ho_list)) or 'none'}, "
          f"listed but absent: {sorted((set(cal_list) | set(ho_list)) - on_disk) or 'none'})")
    expected = {**{c: "calibration" for c in cal_list}, **{c: "heldout" for c in ho_list},
                "clean": "null"}
    bad_split = sorted({r.corruption for r in drift.itertuples()
                        if r.split != expected.get(r.corruption)})
    check(sec, not bad_split, f"split column of stage2_drift.csv agrees with config.py "
                              f"(disagreeing: {bad_split or 'none'})")
    saved_ho = set(ho_saved["corruption"])
    check(sec, saved_ho == set(ho_list) and not saved_ho & set(cal_list),
          f"stage2_heldout.csv holds exactly the held-out corruptions "
          f"({len(saved_ho)} corruptions, {len(ho_saved)} rows, "
          f"calibration corruptions inside: {sorted(saved_ho & set(cal_list)) or 'none'})")
    check(sec, not ho_saved.duplicated(["corruption", "severity"]).any()
          and len(ho_saved) == 5 * len(ho_list),
          f"one row per held-out (corruption, severity): {len(ho_saved)} = 5 x {len(ho_list)}")
    sizes = (drift["n_reference"] + drift["n_batch"]).unique()
    print(f"  info  every drift row: n_reference + n_batch = {sizes.tolist()} "
          f"(n_batch = {sorted(drift['n_batch'].unique().tolist())})")

    # ---- C2: accuracy ------------------------------------------------------
    sec = "C2 accuracy"
    header("C2  Are the accuracies in stage2_heldout.csv identical to stage1_accuracy.csv?")
    m = ho_saved.merge(s1, on=["corruption", "severity"], how="left",
                       suffixes=("", "_s1"), validate="one_to_one")
    check(sec, not m["accuracy_s1"].isna().any(), "every held-out row has a Stage 1 row")
    diff = (m["accuracy"] - m["accuracy_s1"]).abs()
    n_neq = int((m["accuracy"] != m["accuracy_s1"]).sum())
    check(sec, n_neq == 0, f"accuracy: {len(m) - n_neq}/{len(m)} rows exactly equal "
                           f"(max |diff| {diff.max():.3g})")
    diff = (m["accuracy_drop"] - m["accuracy_drop_s1"]).abs()
    n_neq = int((m["accuracy_drop"] != m["accuracy_drop_s1"]).sum())
    check(sec, diff.max() <= 1e-12,
          f"accuracy_drop: equal within 1e-12 on all {len(m)} rows (max |diff| {diff.max():.3g})")
    print(f"  info  {n_neq} of them differ in the last bit only: stage1_accuracy.csv writes "
          f"0.924 - accuracy\n        at full float precision (e.g. 0.06800000000000006), "
          f"the stage 2 files write %.6g (0.068).")
    clean_acc = float(s1.loc[s1.corruption == "clean", "accuracy"].iloc[0])
    recon = (clean_acc - s1["accuracy"] - s1["accuracy_drop"]).abs().max()
    check(sec, recon < 1e-9, f"stage1 accuracy_drop = clean accuracy {clean_acc} - accuracy "
                             f"(max |error| {recon:.2g})")
    check(sec, set(s1["n_images"]) == set(drift["n_batch"]),
          f"Stage 1 and the drift table describe batches of the same size "
          f"({sorted(set(s1['n_images']))} vs {sorted(set(drift['n_batch']))})")

    # ---- weights -----------------------------------------------------------
    header("R1  NNLS weights, recomputed from calibration batches only")
    y_of = s1.set_index(["corruption", "severity"])["accuracy_drop"]
    cal = drift[drift["corruption"].isin(cal_list)].sort_values(["corruption", "severity"])
    ho = drift[drift["corruption"].isin(ho_list)].sort_values(["corruption", "severity"])
    ho = ho.reset_index(drop=True)
    every = drift[drift["corruption"] != "clean"]
    y_cal = y_of.loc[list(zip(cal.corruption, cal.severity))].to_numpy(float)
    print(f"  fitted on {len(cal)} calibration batches; target = accuracy_drop from "
          f"stage1_accuracy.csv; no intercept")

    weights = {}
    for fam in FAMILIES:
        cols = [f"{fam}_{f}" for f in feats]
        X = cal[cols].to_numpy(float)
        w, rss = nnls_by_enumeration(X, y_cal)
        w_bvls = lsq_linear(X, y_cal, bounds=(0, np.inf), method="bvls", tol=1e-14).x
        weights[fam] = w
        print(f"\n  [{fam}]  " + "  ".join(f"{f} {wj:.6f}" for f, wj in zip(feats, w)))
        check("R1 weights", np.abs(w - w_bvls).max() < 1e-9,
              f"{fam}: subset enumeration and BVLS agree (max |diff| "
              f"{np.abs(w - w_bvls).max():.2g})")
        check("R1 weights", kkt_violation(X, y_cal, w) < 1e-9,
              f"{fam}: KKT conditions hold (max violation {kkt_violation(X, y_cal, w):.2g})")

    # Negative control: would weights fitted with held-out rows also reproduce
    # the saved scores? If they would, the scores could not tell the splits apart.
    print("\n  Negative control - weights fitted on other rows, scored on held-out, "
          "compared with the saved weighted scores:")
    for fam in FAMILIES:
        cols = [f"{fam}_{f}" for f in feats]
        for label, rows in (("all 95 corrupted", every), ("held-out only", ho)):
            yy = y_of.loc[list(zip(rows.corruption, rows.severity))].to_numpy(float)
            w_other, _ = nnls_by_enumeration(rows[cols].to_numpy(float), yy)
            dev = np.abs(ho[cols].to_numpy(float) @ w_other
                         - ho_saved[f"weighted_{fam}"].to_numpy(float)).max()
            print(f"    {fam}, fitted on {label:17s}: max |diff| {dev:.4f}")

    # ---- held-out table ----------------------------------------------------
    header("R2  stage2_heldout.csv - each held-out batch recomputed")
    key = ["corruption", "severity"]
    if not (ho[key].to_numpy() == ho_saved.sort_values(key)[key].to_numpy()).all():
        raise SystemExit("held-out rows do not align")
    ho_saved = ho_saved.sort_values(key).reset_index(drop=True)
    mine = pd.DataFrame({"corruption": ho.corruption, "severity": ho.severity})
    mine["accuracy_drop"] = y_of.loc[list(zip(ho.corruption, ho.severity))].to_numpy(float)
    for fam in FAMILIES:
        X = ho[[f"{fam}_{f}" for f in feats]].to_numpy(float)
        mine[f"unweighted_{fam}"] = X.mean(axis=1)
        mine[f"weighted_{fam}"] = X @ weights[fam]
        contrib = X * weights[fam]
        top = contrib.argmax(axis=1)
        dom = np.where(contrib.max(axis=1) > 0, np.array(feats)[top], None)
        mine[f"dominant_feature_{fam}"] = dom
        srt = np.sort(contrib, axis=1)
        mine[f"_tie_{fam}"] = (srt[:, -1] - srt[:, -2]) <= 1e-12 * np.abs(srt[:, -1]).clip(1e-300)
    for k in ("ne", "mc"):   # ATC predictions are taken as saved
        mine[f"atc_{k}_pred_drop"] = ho_saved[f"atc_{k}_pred_drop"]

    for fam in FAMILIES:
        col = f"unweighted_{fam}"
        check("R2 held-out", (ho_saved[col].to_numpy() == ho[col].to_numpy()).all(),
              f"{col} in stage2_heldout.csv is an exact copy of stage2_drift.csv")
    print("  note  unweighted_* was stored as the mean of UNROUNDED per-feature drift "
          "(stage2_drift.py);\n        here it is the mean of the 6-digit values in the "
          "CSV. weighted_* was computed\n        from the 6-digit CSV values both times, so "
          "only unweighted_* carries input rounding.\n")

    num_cols = ["unweighted_ks", "weighted_ks", "unweighted_w", "weighted_w"]
    print(f"  {'column':16s} {'n':>3s} {'max |diff|':>11s} {'> 1e-6':>7s} "
          f"{'> CSV rounding':>15s} {'> input rounding':>17s}")
    for col in num_cols:
        fam = col.split("_")[1]
        X = ho[[f"{fam}_{f}" for f in feats]].to_numpy(float)
        st = []
        for i, r in enumerate(ho.itertuples()):
            bound = None
            if col.startswith("unweighted"):
                bound = (np.mean([half_unit_6sig(v) for v in X[i]])
                         + half_unit_6sig(ho_saved.loc[i, col]))
            st.append(record("stage2_heldout.csv", f"{r.corruption} s{r.severity}", col,
                             ho_saved.loc[i, col], mine.loc[i, col], bound))
        d = np.abs(mine[col] - ho_saved[col])
        print(f"  {col:16s} {len(d):3d} {d.max():11.3g} {int((d > TOL).sum()):7d} "
              f"{st.count('DIFF') + st.count('ok**'):15d} {st.count('DIFF'):17d}")

    for fam in FAMILIES:
        col = f"dominant_feature_{fam}"
        saved = ho_saved[col].where(ho_saved[col].notna(), None)
        same = [a == b for a, b in zip(saved, mine[col])]
        for i, s in enumerate(same):
            RECORDS.append(("stage2_heldout.csv", f"{ho.corruption[i]} s{ho.severity[i]}", col,
                            saved[i], mine[col][i], np.nan, "ok" if s else "DIFF"))
        n_ties = int(mine[f"_tie_{fam}"].sum())
        print(f"  {col:16s} {len(same):3d}   identical: {sum(same)}/{len(same)}"
              f"   (near-ties in the top contribution: {n_ties})")
        counts = pd.Series(mine[col]).value_counts(dropna=False).to_dict()
        print(f"      recomputed distribution: {counts}")

    # ---- comparison table --------------------------------------------------
    header("R3  stage2_comparison.csv - Spearman, p-value, cluster-bootstrap CI, MAE")
    y = mine["accuracy_drop"].to_numpy(float)
    methods = comp_saved[comp_saved["role"] != "difference"]
    diffs = comp_saved[comp_saved["role"] == "difference"]
    score_cols = methods["column"].tolist()
    unknown = [c for c in score_cols if c not in mine.columns]
    if unknown:
        raise SystemExit(f"comparison table names columns this script does not compute: {unknown}")

    print(f"  bootstrap: {N_BOOT} resamples of {mine['corruption'].nunique()} corruption "
          f"types, seed {seed} (config.SEED) ...")
    boot = cluster_bootstrap_rhos(mine, score_cols, "accuracy_drop", seed)
    print(f"  bootstrap: same, seed {ALT_SEED} (sensitivity only) ...")
    boot_alt = cluster_bootstrap_rhos(mine, score_cols, "accuracy_drop", ALT_SEED)

    recomputed = {}
    for c in score_cols:
        rho = spearman(mine[c], y)
        ci, n_nan = percentile_ci(boot[c])
        mae = float(np.abs(mine[c] - y).mean()) \
            if c.startswith(("weighted", "atc")) else np.nan   # unweighted has no drop scale
        recomputed[c] = {"n_batches": len(mine), "spearman": rho, "p_value": spearman_p(rho, len(y)),
                         "ci_low": ci[0], "ci_high": ci[1], "mae_drop": mae, "_nan": n_nan}
    for c in diffs["column"]:
        a, b = c.split("-")
        ci, n_nan = percentile_ci(boot[a] - boot[b])
        recomputed[c] = {"n_batches": len(mine),
                         "spearman": recomputed[a]["spearman"] - recomputed[b]["spearman"],
                         "p_value": np.nan, "ci_low": ci[0], "ci_high": ci[1],
                         "mae_drop": np.nan, "_nan": n_nan}

    fields = ["n_batches", "spearman", "p_value", "ci_low", "ci_high", "mae_drop"]
    print(f"\n  {'row':30s} {'field':9s} {'saved':>13s} {'recomputed':>13s} "
          f"{'|diff|':>9s} {'rel':>8s}  status")
    for r in comp_saved.itertuples():
        for f in fields:
            stored, mine_v = getattr(r, f), recomputed[r.column][f]
            st = record("stage2_comparison.csv", r.column, f, stored, mine_v)
            d = RECORDS[-1][5]
            rel = d / abs(stored) if not pd.isna(stored) and stored != 0 and not pd.isna(d) \
                else np.nan
            fmt = lambda v: "         -" if pd.isna(v) else f"{v:13.6g}"
            print(f"  {r.column[:30]:30s} {f:9s} {fmt(stored):>13s} {fmt(mine_v):>13s} "
                  f"{'' if pd.isna(d) else f'{d:9.2g}':>9s} "
                  f"{'' if pd.isna(rel) else f'{rel:8.1g}':>8s}  {st}")
    n_nan = {c: v["_nan"] for c, v in recomputed.items() if v["_nan"]}
    print(f"\n  bootstrap resamples with an undefined Spearman: {n_nan or 'none'}")

    header(f"R4  Monte Carlo sensitivity of the CIs: seed {seed} vs seed {ALT_SEED}")
    print(f"  {'row':30s} {'seed ' + str(seed):>20s} {'seed ' + str(ALT_SEED):>22s} "
          f"{'max shift':>10s}")
    for c in score_cols + diffs["column"].tolist():
        if "-" in c:
            a, b = c.split("-")
            alt, _ = percentile_ci(boot_alt[a] - boot_alt[b])
        else:
            alt, _ = percentile_ci(boot_alt[c])
        base = (recomputed[c]["ci_low"], recomputed[c]["ci_high"])
        shift = max(abs(alt[0] - base[0]), abs(alt[1] - base[1]))
        print(f"  {c[:30]:30s} [{base[0]:+.3f}, {base[1]:+.3f}]   "
              f"[{alt[0]:+.3f}, {alt[1]:+.3f}]   {shift:10.3f}")

    # ---- ATC ---------------------------------------------------------------
    atc_calibration_check()
    sec = "C3 ATC consistency"
    print("\n  Numerical consistency of the saved ATC columns:")
    for k in ("ne", "mc"):
        implied = ho_saved[f"atc_{k}_accuracy"] + ho_saved[f"atc_{k}_pred_drop"]
        check(sec, implied.max() - implied.min() < 2e-6,
              f"ATC-{k.upper()}: accuracy + pred_drop is one constant (the clean "
              f"reference accuracy) = {implied.mean():.6f}, spread {implied.max() - implied.min():.2g}")
        n_img = int(drift["n_batch"].iloc[0])
        frac = ho_saved[f"atc_{k}_accuracy"] * n_img
        check(sec, (frac - frac.round()).abs().max() < 1e-6 * n_img,
              f"ATC-{k.upper()}: every predicted accuracy is a count out of {n_img} images")
    print(f"  info  that constant differs from the clean accuracy of images [0, K) in "
          f"stage1_accuracy.csv ({clean_acc}),\n"
          f"        so the reference ATC was calibrated on is not the clean copy of the "
          f"batch images.")

    # ---- verdict -----------------------------------------------------------
    header("SUMMARY")
    rec = pd.DataFrame(RECORDS, columns=["file", "key", "field", "stored", "recomputed",
                                         "absdiff", "status"])
    for f, g in rec.groupby("file"):
        c = g["status"].value_counts().to_dict()
        print(f"  {f:24s} {len(g):4d} values: ok {c.get('ok', 0)}, "
              f"ok* (output rounding) {c.get('ok*', 0)}, "
              f"ok** (input rounding) {c.get('ok**', 0)}, DIFF {c.get('DIFF', 0)}")
    diffs_found = rec[rec["status"] == "DIFF"]
    if len(diffs_found):
        print("\n  Differences not explained by rounding:")
        print(diffs_found.to_string(index=False))
    explained = rec[rec["status"] == "ok**"]
    if len(explained):
        print("\n  Beyond the stored value's own rounding, but within what rounding the six "
              "6-digit inputs\n  can produce through the mean:")
        print(explained.to_string(index=False))
    rounding = rec[rec["status"] == "ok*"]
    if len(rounding):
        print(f"\n  Values off by more than 1e-6 but within the 6-significant-digit storage "
              f"(largest {rounding['absdiff'].max():.2g}):")
        print(rounding.to_string(index=False, max_rows=20))
    print(f"\n  Consistency checks failed: {len(FAILURES)}")
    for s, msg in FAILURES:
        print(f"    [{s}] {msg}")
    ok_all = not len(diffs_found) and not FAILURES
    print(f"\n  VERDICT: {'all recomputed values and checks agree' if ok_all else 'see above'}")
    return 0 if ok_all else 1


if __name__ == "__main__":
    sys.exit(main())
