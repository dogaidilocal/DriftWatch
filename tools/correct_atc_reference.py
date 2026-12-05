"""Correction, 5 Dec 2026: measure ATC's predicted drop against 0.9240.

stage2_evaluate.py wrote
    atc_*_pred_drop = 0.9265 - atc_*_accuracy
where 0.9265 is the accuracy on the clean reference images [K, 10000) that ATC is
calibrated on. The true drop it is compared with is
    accuracy_drop   = 0.9240 - accuracy
where 0.9240 is the clean accuracy of images [0, K), the clean copies of the batch
images (stage1_accuracy.csv). The two drops were measured from different baselines,
so ATC's MAE carried a constant 0.0025 offset that came from the baselines, not from
ATC's estimate. Found by tools/verify_week10.py.

This script rewrites, from the saved files alone and without re-running anything:
  stage2_atc.csv, stage2_heldout.csv   atc_ne_pred_drop, atc_mc_pred_drop
                                       = 0.9240 - atc_*_accuracy
  stage2_comparison.csv                mae_drop of the ATC-NE and ATC-MC rows
Then |pred_drop - accuracy_drop| = |atc_accuracy - accuracy|: the MAE is ATC's
accuracy-estimation error.

Untouched: every other field, byte for byte. The held-out evaluation is not re-run.
Spearman values, p-values and bootstrap CIs are not rewritten: a constant shift
leaves every rank unchanged, and the script asserts that before writing.

ATC's accuracy estimates are not changed. They never depended on either baseline;
0.9265 is still the error rate the threshold is calibrated to.

Idempotent: the new values are derived from atc_*_accuracy, not from the old drops.

Usage:
    python tools/correct_atc_reference.py
"""
import csv
import io
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

RES = Path(__file__).resolve().parent.parent / "results"
KINDS = ("ne", "mc")


def read_rows(path):
    text = path.read_text(encoding="utf-8")
    if "\r\n" in text:
        raise SystemExit(f"{path.name}: expected LF line endings")
    rows = list(csv.reader(io.StringIO(text, newline="")))
    return rows[0], rows[1:], text


def write_rows(path, header, rows):
    buf = io.StringIO(newline="")
    csv.writer(buf, lineterminator="\n").writerows([header] + rows)
    path.write_text(buf.getvalue(), encoding="utf-8", newline="")


def fmt(x):
    return "%.6g" % x   # the files' own float format


def main():
    header, rows, _ = read_rows(RES / "stage1_accuracy.csv")
    c = header.index
    clean = [r for r in rows if r[c("corruption")] == "clean"]
    baseline = float(clean[0][c("accuracy")])
    if len(clean) != 1 or abs(baseline - 0.924) > 1e-12:
        raise SystemExit(f"unexpected clean baseline {baseline}")
    print(f"baseline: clean accuracy of images [0, K) = {baseline:.4f}")

    # ---- the two per-batch tables -----------------------------------------
    for name in ("stage2_atc.csv", "stage2_heldout.csv"):
        path = RES / name
        header, rows, before = read_rows(path)
        c = header.index
        changed = 0
        for r in rows:
            for k in KINDS:
                new = fmt(baseline - float(r[c(f"atc_{k}_accuracy")]))
                if r[c(f"atc_{k}_pred_drop")] != new:
                    r[c(f"atc_{k}_pred_drop")] = new
                    changed += 1
        write_rows(path, header, rows)
        print(f"{name}: {changed} pred_drop cells rewritten in {len(rows)} rows")

        # Every other field must be byte-identical.
        old_rows = list(csv.reader(io.StringIO(before, newline="")))[1:]
        keep = [i for i, h in enumerate(header) if not h.endswith("_pred_drop")]
        if any(o[i] != n[i] for o, n in zip(old_rows, rows) for i in keep):
            raise SystemExit(f"{name}: a field other than pred_drop changed")

    # ---- MAE in the comparison table ----------------------------------------
    header, rows, _ = read_rows(RES / "stage2_heldout.csv")
    c = header.index
    drop = np.array([float(r[c("accuracy_drop")]) for r in rows])
    acc = {k: np.array([float(r[c(f"atc_{k}_accuracy")]) for r in rows]) for k in KINDS}
    pred = {k: baseline - acc[k] for k in KINDS}
    old_pred = {k: 0.9265 - acc[k] for k in KINDS}

    path = RES / "stage2_comparison.csv"
    header, crow, before = read_rows(path)
    c = header.index
    for k in KINDS:
        rho_new = spearmanr(pred[k], drop).statistic
        rho_old = spearmanr(old_pred[k], drop).statistic
        if rho_new != rho_old:
            raise SystemExit(f"ATC-{k.upper()}: Spearman changed under a constant shift")
        row = next(r for r in crow if r[c("column")] == f"atc_{k}_pred_drop")
        new_mae = fmt(np.abs(pred[k] - drop).mean())
        print(f"ATC-{k.upper()}: mae_drop {row[c('mae_drop')]} -> {new_mae}   "
              f"(Spearman {row[c('spearman')]}, unchanged: verified identical ranks)")
        row[c("mae_drop")] = new_mae
    write_rows(path, header, crow)

    old_rows = list(csv.reader(io.StringIO(before, newline="")))[1:]
    for o, n in zip(old_rows, crow):
        for i, h in enumerate(header):
            if o[i] != n[i] and not (h == "mae_drop" and n[c("column")].startswith("atc_")):
                raise SystemExit(f"stage2_comparison.csv: unexpected change in {h}")


if __name__ == "__main__":
    main()
