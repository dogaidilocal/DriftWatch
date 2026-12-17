"""Stage 3, week 13 (step 3): Shapley attribution, scored against the pre-registered map.

EXPLORATORY. The held-out set was used in week 10 and the blind-spot types were
identified from it, so every held-out number this script reports is exploratory,
not confirmatory (results/stage3_prereg.md, section 7). Every file it writes says
so.

For each batch the attributed factor is argmax_j phi_j, the feature with the
largest Shapley value (results/stage3_shapley.csv). It is scored against the
ground-truth map fixed in results/stage3_prereg.md (commit e9f5ba0):
  hit      the type has admissible features and the named one is among them
  miss     the type has admissible features and the named one is not, or there is
           a tie for first place (no attribution)
  unscored the type is in the no-admissible group. These are reported separately,
           with the margin, because a confident wrong answer there is the failure
           that matters
The baseline is week 10's argmax(w_j * d_j) rule as stored in
results/stage2_heldout.csv, scored with the same map.

Margin: raw = phi_(1) - phi_(2); normalised = raw / sum_j |phi_j|; confident if
the normalised margin is >= 0.25 (fixed in the pre-registration).

Also reported, as a description and not as a change to the rule: how often the
largest phi is <= 0, i.e. no feature raises the predicted drop above the
calibration mean. Brightness has zero weight in every coalition, so its phi is 0
and the argmax names it whenever every other phi is negative.

Run once. It refuses to run again while results/stage3_report.md exists: the
evaluation is done once, as in week 10. To re-run deliberately, delete that file
and say why in the commit.

Reads results/stage3_shapley.csv and results/stage2_heldout.csv. Writes
  results/stage3_attribution.csv  every corrupted batch: factor, outcome, margin, KS and W
  results/stage3_combined.csv     the Method B output, held-out: ATC magnitude +
                                  Shapley factor + true drop
  results/stage3_report.md        the four pre-registered quantities and P1-P6

    python src/stage3_attribution.py
"""
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np
import pandas as pd

from config import CALIBRATION_CORRUPTIONS, HELDOUT_CORRUPTIONS, RESULTS_DIR

FEATURES = ["sharpness", "noise", "brightness", "contrast", "edge_density", "colourfulness"]
FAMILIES = (("ks", "KS", "primary"), ("w", "Wasserstein", "secondary"))

SHAPLEY_CSV = RESULTS_DIR / "stage3_shapley.csv"
HELDOUT_CSV = RESULTS_DIR / "stage2_heldout.csv"
ATTRIBUTION_CSV = RESULTS_DIR / "stage3_attribution.csv"
COMBINED_CSV = RESULTS_DIR / "stage3_combined.csv"
REPORT_MD = RESULTS_DIR / "stage3_report.md"

EXPLORATORY = "exploratory (held-out set already used in week 10)"
IN_SAMPLE = "in-sample (calibration; fits used these rows; not evidence)"

# --- fixed in results/stage3_prereg.md, section 3 and 4 --------------------------
BLUR = {"sharpness", "edge_density"}
ADMISSIBLE = {                      # None = no admissible feature (not scored)
    "gaussian_noise": {"noise"}, "shot_noise": {"noise"},
    "impulse_noise": {"noise"}, "speckle_noise": {"noise"},
    "gaussian_blur": BLUR, "defocus_blur": BLUR, "motion_blur": BLUR,
    "zoom_blur": BLUR, "glass_blur": BLUR,
    "fog": {"brightness", "contrast"},
    "frost": None, "snow": None, "spatter": None,
    "brightness": {"brightness"}, "contrast": {"contrast"}, "saturate": {"colourfulness"},
    "jpeg_compression": None, "pixelate": None, "elastic_transform": None,
}
BORDERLINE = ("glass_blur", "fog")          # moved to "none" in the sensitivity analysis
FAMILY = {
    "gaussian_noise": "noise", "shot_noise": "noise", "impulse_noise": "noise",
    "speckle_noise": "noise",
    "defocus_blur": "blur", "glass_blur": "blur", "motion_blur": "blur",
    "zoom_blur": "blur", "gaussian_blur": "blur",
    "snow": "weather", "frost": "weather", "fog": "weather", "brightness": "weather",
    "spatter": "weather",
    "contrast": "digital", "elastic_transform": "digital", "pixelate": "digital",
    "jpeg_compression": "digital", "saturate": "digital",
}
CONFIDENT = 0.25
KNOWN_BASELINE_KS = (8, 40)                 # stated in the pre-registration, section 2
NULL_TOL = 1e-12                            # round-off tolerance for phi = 0 (prereg, section 6)
# ---------------------------------------------------------------------------------


def group(t):
    a = ADMISSIBLE[t]
    return "none" if a is None else "single" if len(a) == 1 else "set"


def attribute(phi):
    """(factor or None on a tie, raw margin, normalised margin, top phi)."""
    order = np.argsort(-phi, kind="stable")
    top, second = phi[order[0]], phi[order[1]]
    total = np.abs(phi).sum()
    norm = (top - second) / total if total > 0 else float("nan")
    factor = None if top == second else FEATURES[order[0]]
    return factor, top - second, norm, top


def outcome(t, factor, admissible=None):
    a = ADMISSIBLE[t] if admissible is None else admissible
    if a is None:
        return "unscored"
    return "hit" if factor in a else "miss"


def counts(series):
    c = Counter(x if isinstance(x, str) else "(tie)" for x in series)
    return ", ".join(f"{k} {v}" for k, v in sorted(c.items(), key=lambda kv: (-kv[1], kv[0])))


def main():
    if REPORT_MD.exists():
        raise SystemExit(f"{REPORT_MD.name} exists: the Stage 3 evaluation has already run. "
                         "Delete it deliberately (and say why in the commit) to run again.")
    assert set(ADMISSIBLE) == set(CALIBRATION_CORRUPTIONS) | set(HELDOUT_CORRUPTIONS) == set(FAMILY)

    sh = pd.read_csv(SHAPLEY_CSV, keep_default_na=False)
    ho = pd.read_csv(HELDOUT_CSV)
    sh = sh[sh.corruption != "clean"].sort_values(["split", "corruption", "severity"])
    keys = ["corruption", "severity"]

    rows = []
    for _, r in sh.iterrows():
        row = {"corruption": r.corruption, "severity": int(r.severity), "split": r.split,
               "family": FAMILY[r.corruption], "group": group(r.corruption),
               "admissible": "+".join(sorted(ADMISSIBLE[r.corruption] or [])) or "(none)",
               "accuracy_drop": r.accuracy_drop,
               "evidence": EXPLORATORY if r.split == "heldout" else IN_SAMPLE}
        for fam, _, _ in FAMILIES:
            phi = np.array([r[f"phi_{fam}_{f}"] for f in FEATURES], dtype=float)
            factor, raw, norm, top = attribute(phi)
            row.update({f"factor_{fam}": factor or "(tie)", f"top_phi_{fam}": top,
                        f"margin_{fam}": raw, f"norm_margin_{fam}": norm,
                        f"confident_{fam}": bool(norm >= CONFIDENT),
                        f"outcome_{fam}": outcome(r.corruption, factor)})
        rows.append(row)
    att = pd.DataFrame(rows)

    # Baseline: week 10's stored rule, held-out only.
    base = ho[keys + ["dominant_feature_ks", "dominant_feature_w", "atc_ne_pred_drop"]]
    att = att.merge(base, on=keys, how="left")
    for fam, _, _ in FAMILIES:
        att[f"baseline_factor_{fam}"] = att.pop(f"dominant_feature_{fam}")
        att[f"baseline_outcome_{fam}"] = [
            outcome(t, f) if s == "heldout" else "" for t, f, s in
            zip(att.corruption, att[f"baseline_factor_{fam}"], att.split)]
    atc = att.pop("atc_ne_pred_drop")

    h = att[att.split == "heldout"].copy()
    assert len(h) == 60 and h.baseline_factor_ks.notna().all(), "held-out rows or baseline missing"
    scor = h[h.group != "none"]
    blind = h[h.group == "none"]

    cols_out = ["corruption", "severity", "split", "family", "group", "admissible",
                "accuracy_drop"] + [c for fam, _, _ in FAMILIES for c in (
                    f"factor_{fam}", f"outcome_{fam}", f"top_phi_{fam}", f"margin_{fam}",
                    f"norm_margin_{fam}", f"confident_{fam}",
                    f"baseline_factor_{fam}", f"baseline_outcome_{fam}")] + ["evidence"]
    att[cols_out].to_csv(ATTRIBUTION_CSV, index=False, float_format="%.6g")

    comb = h[keys + ["family", "accuracy_drop"]].copy()
    comb["atc_ne_pred_drop"] = atc[h.index].to_numpy()
    comb["atc_abs_error"] = (comb.atc_ne_pred_drop - comb.accuracy_drop).abs()
    comb["attributed_factor"] = h.factor_ks
    comb["norm_margin"] = h.norm_margin_ks
    comb["confident"] = h.confident_ks
    comb["admissible"] = h.admissible
    comb["attribution_outcome"] = h.outcome_ks
    comb["attributed_factor_w"] = h.factor_w
    comb["evidence"] = EXPLORATORY
    comb.to_csv(COMBINED_CSV, index=False, float_format="%.6g")

    # ------------------------------------------------------------------ report
    def hits(df, col):
        return int((df[col] == "hit").sum()), len(df)

    L = []
    say = L.append
    say("# Stage 3 report: Method B, Shapley attribution on top of ATC")
    say("")
    say("> **EXPLORATORY, NOT CONFIRMATORY.** Every held-out number in this report is "
        "exploratory. The held-out set was used once already, in week 10. The blind-spot "
        "types were identified from it. The week 10 rule's per-batch attributions were "
        "known when the predictions were written. The sampling unit is the corruption "
        "type (8 scorable, 4 no-admissible held-out types), not the batch. A "
        "confirmatory test needs a perceptually dissimilar corruption set "
        "(CIFAR-10-C-bar, Mintun et al. 2021). See `results/stage3_prereg.md`, sections 2 "
        "and 7.")
    say("")
    say("Pre-registration: `results/stage3_prereg.md`, commit e9f5ba0, made before any "
        "Stage 3 code existed. The Shapley values come from `src/stage3_shapley.py`: "
        "NNLS with a free intercept, fitted on the 35 calibration batches only, all 64 "
        "coalitions, exact. The attribution is argmax phi, scored against the "
        "pre-registered map. Drift values carry the K = 2000 images-per-severity override. "
        "The verification is in `tools/verify_week13.py` and `results/verify_week13.log` "
        "(step 4).")
    say("")

    # 1 and 2
    say("## 1-2. Attribution accuracy on the scorable held-out subset (exploratory)")
    say("")
    say("40 batches: 8 types x 5 severities, the types with an admissible feature.")
    say("")
    say("| drift family | Shapley (argmax phi) | week 10 rule (argmax w*d) |")
    say("|---|---|---|")
    for fam, name, role in FAMILIES:
        s, b = hits(scor, f"outcome_{fam}"), hits(scor, f"baseline_outcome_{fam}")
        say(f"| {name} ({role}) | {s[0]} / {s[1]} = {s[0] / s[1]:.3f} | "
            f"{b[0]} / {b[1]} = {b[0] / b[1]:.3f} |")
    say("")
    sens = scor[~scor.corruption.isin(BORDERLINE)]
    say(f"Sensitivity analysis (pre-registered, secondary): glass_blur and fog moved to "
        f"\"none\", {len(sens)} batches.")
    say("")
    say("| drift family | Shapley | week 10 rule |")
    say("|---|---|---|")
    for fam, name, role in FAMILIES:
        s, b = hits(sens, f"outcome_{fam}"), hits(sens, f"baseline_outcome_{fam}")
        say(f"| {name} | {s[0]} / {s[1]} = {s[0] / s[1]:.3f} | {b[0]} / {b[1]} = {b[0] / b[1]:.3f} |")
    say("")
    for fam, name, _ in FAMILIES:
        nonpos = h[h[f"top_phi_{fam}"] <= NULL_TOL]
        say(f"{name}: in {len(nonpos)} of 60 held-out batches the largest phi is <= 0 "
            f"(within the {NULL_TOL:g} round-off tolerance: brightness's phi is 0 up to "
            f"round-off). No feature raises the predicted drop above the calibration "
            f"mean, and the argmax then names the least negative one. Named in those batches: "
            f"{counts(nonpos[f'factor_{fam}']) or '-'}; outcomes: "
            f"{counts(nonpos[f'outcome_{fam}']) or '-'}.")
        say("")

    # 3
    say("## 3. Breakdown by corruption family and type (exploratory)")
    say("")
    say("Hits out of 5 severities per type. The type is the sampling unit.")
    say("")
    say("| family | type | group | admissible | Shapley KS: named | KS hits | week 10 KS hits "
        "| Shapley W: named | W hits | week 10 W hits |")
    say("|---|---|---|---|---|---|---|---|---|---|")
    for fam_name in ("noise", "blur", "weather", "digital"):
        sub = h[h.family == fam_name]
        for t in sorted(sub.corruption.unique()):
            g = sub[sub.corruption == t]
            def hc(col):
                return "-" if group(t) == "none" else f"{int((g[col] == 'hit').sum())}/5"
            say(f"| {fam_name} | {t} | {group(t)}{' (borderline)' if t in BORDERLINE else ''} "
                f"| {g.admissible.iloc[0]} | {counts(g.factor_ks)} | {hc('outcome_ks')} "
                f"| {hc('baseline_outcome_ks')} | {counts(g.factor_w)} | {hc('outcome_w')} "
                f"| {hc('baseline_outcome_w')} |")
    say("")
    say("| family | scorable batches | Shapley KS hits | week 10 KS hits | Shapley W hits "
        "| week 10 W hits |")
    say("|---|---|---|---|---|---|")
    for fam_name in ("noise", "blur", "weather", "digital"):
        g = scor[scor.family == fam_name]
        say(f"| {fam_name} | {len(g)} | {hits(g, 'outcome_ks')[0]} | "
            f"{hits(g, 'baseline_outcome_ks')[0]} | {hits(g, 'outcome_w')[0]} | "
            f"{hits(g, 'baseline_outcome_w')[0]} |")
    say("")

    # 4
    say("## 4. No-admissible group: what Shapley names, and how confidently (exploratory)")
    say("")
    say(f"20 batches: frost, spatter, elastic_transform, jpeg_compression. No answer is "
        f"correct here. \"Confident\" means a normalised margin >= {CONFIDENT}, where the "
        f"margin is (phi_1 - phi_2) / sum |phi|.")
    say("")
    say("| type | drift family | named (s1 to s5) | normalised margin (s1 to s5) | confident |")
    say("|---|---|---|---|---|")
    for t in sorted(blind.corruption.unique()):
        g = blind[blind.corruption == t].sort_values("severity")
        for fam, name, _ in FAMILIES:
            say(f"| {t} | {name} | {', '.join(g[f'factor_{fam}'])} | "
                f"{', '.join(f'{m:.2f}' for m in g[f'norm_margin_{fam}'])} | "
                f"{int(g[f'confident_{fam}'].sum())}/5 |")
    say("")
    for fam, name, _ in FAMILIES:
        hit_m = scor.loc[scor[f"outcome_{fam}"] == "hit", f"norm_margin_{fam}"]
        say(f"{name}: confident in {int(blind[f'confident_{fam}'].sum())} of 20 no-admissible "
            f"batches. Median normalised margin {blind[f'norm_margin_{fam}'].median():.3f} "
            f"there, against {hit_m.median() if len(hit_m) else float('nan'):.3f} among the "
            f"{len(hit_m)} scorable hits (descriptive).")
        say("")

    # Combined
    say("## Method B output (exploratory)")
    say("")
    say(f"`results/stage3_combined.csv`: one row per held-out batch, with ATC-NE's "
        f"predicted drop as the magnitude (MAE {comb.atc_abs_error.mean():.4f} against the "
        f"true drop), Shapley-KS's top factor as the attribution, and the true drop.")
    say("")

    # Predictions
    s_ks, b_ks = hits(scor, "outcome_ks"), hits(scor, "baseline_outcome_ks")
    s_w, b_w = hits(scor, "outcome_w"), hits(scor, "baseline_outcome_w")
    noise = scor[scor.family == "noise"]
    zg = scor[scor.corruption.isin(["zoom_blur", "gaussian_blur"])]
    glass = scor[scor.corruption == "glass_blur"]
    p = [
        ("P1", "Shapley KS hit rate on 40 scorable > week 10 rule's (known: 8/40)",
         f"{s_ks[0]}/40 vs {b_ks[0]}/40", s_ks[0] > b_ks[0]),
        ("P2", "noise family: Shapley KS hits > week 10 rule's (3/15)",
         f"{hits(noise, 'outcome_ks')[0]}/15 vs {hits(noise, 'baseline_outcome_ks')[0]}/15",
         hits(noise, "outcome_ks")[0] > hits(noise, "baseline_outcome_ks")[0]),
        ("P3", "zoom_blur + gaussian_blur: Shapley KS names sharpness or edge density in >= 5 of 10",
         f"{hits(zg, 'outcome_ks')[0]}/10", hits(zg, "outcome_ks")[0] >= 5),
        ("P4", "glass_blur: Shapley KS misses in >= 3 of 5 (not an independent test)",
         f"{int((glass.outcome_ks == 'miss').sum())}/5 missed", int((glass.outcome_ks == "miss").sum()) >= 3),
        ("P5", "no-admissible group: Shapley KS confident (margin >= 0.25) in >= 5 of 20",
         f"{int(blind.confident_ks.sum())}/20", int(blind.confident_ks.sum()) >= 5),
        ("P6", "Wasserstein: Shapley W hit rate on 40 scorable >= week 10 W rule's",
         f"{s_w[0]}/40 vs {b_w[0]}/40", s_w[0] >= b_w[0]),
    ]
    say("## Pre-registered predictions (exploratory)")
    say("")
    say("| | prediction | observed | held? |")
    say("|---|---|---|---|")
    for pid, text, obs, held in p:
        say(f"| {pid} | {text} | {obs} | {'yes' if held else '**no**'} |")
    say("")
    if (b_ks[0], b_ks[1]) != KNOWN_BASELINE_KS:
        say(f"**Inconsistency:** the pre-registration states the week 10 KS rule scores "
            f"{KNOWN_BASELINE_KS[0]}/{KNOWN_BASELINE_KS[1]}; recomputed here it scores "
            f"{b_ks[0]}/{b_ks[1]}.")
    else:
        say(f"The week 10 KS rule scores {b_ks[0]}/{b_ks[1]} here, as the pre-registration "
            f"stated in advance.")
    say("")
    ss, sb = hits(sens, "outcome_ks"), hits(sens, "baseline_outcome_ks")
    say(f"Robustness of P1 under the pre-registered sensitivity analysis (glass_blur and "
        f"fog moved to \"none\"): Shapley KS {ss[0]}/{ss[1]} vs week 10 rule {sb[0]}/{sb[1]}, "
        f"so P1 {'still holds' if ss[0] > sb[0] else 'does not hold there'}. Shapley KS's "
        f"hits on glass_blur: {hits(glass, 'outcome_ks')[0]}/5.")
    say("")

    # Secondary: in-sample
    cal = att[(att.split == "calibration") & (att.group != "none")]
    say("## Secondary: calibration batches, in-sample (not evidence)")
    say("")
    say("The 64 fits used these rows, so this only shows whether the attribution works "
        "even on the data it was fitted to.")
    say("")
    say("| type | admissible | Shapley KS: named | KS hits | Shapley W: named | W hits |")
    say("|---|---|---|---|---|---|")
    for t in sorted(cal.corruption.unique()):
        g = cal[cal.corruption == t]
        say(f"| {t} | {g.admissible.iloc[0]} | {counts(g.factor_ks)} | "
            f"{int((g.outcome_ks == 'hit').sum())}/5 | {counts(g.factor_w)} | "
            f"{int((g.outcome_w == 'hit').sum())}/5 |")
    say("")
    for fam, name, _ in FAMILIES:
        c = hits(cal, f"outcome_{fam}")
        say(f"- {name}: {c[0]} / {c[1]} in-sample.")
    say("")

    REPORT_MD.write_text("\n".join(L) + "\n", encoding="utf-8", newline="\n")
    print("\n".join(L))
    print(f"\nwrote {ATTRIBUTION_CSV.name}, {COMBINED_CSV.name}, {REPORT_MD.name}  [{EXPLORATORY}]")


if __name__ == "__main__":
    main()
