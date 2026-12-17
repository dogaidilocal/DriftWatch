"""Verify that severity slicing picks the right block.

This is the one piece of data handling that can be silently wrong: if the
severity offset is off, every accuracy figure in the study is attached to the
wrong severity and nothing downstream reveals it.

Runs on fake data written to a temporary directory, never on data/CIFAR-10-C:
data.py is pointed at the temporary directory for the duration of the test and
pointed back afterwards. Uses the current DW_IMAGES_PER_SEVERITY, as data.py does.

    python tests/test_slicing.py
"""
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import numpy as np

import data
from config import IMAGES_PER_SEVERITY as K
from make_fake_data import write_fake

FAILURES = []


def check(label, condition, detail=""):
    status = "PASS" if condition else "FAIL"
    print(f"  [{status}] {label}{'  ' + detail if detail else ''}")
    if not condition:
        FAILURES.append(label)


def run_checks(fake_dir):
    labels = data.load_labels()
    check(f"labels length is {K}", labels.shape == (K,), str(labels.shape))
    fake_labels = np.load(fake_dir / "labels.npy")
    check("labels come from the fake directory", np.array_equal(labels, fake_labels))

    means = []
    for sev in (1, 2, 3, 4, 5):
        imgs, lab = data.load_corruption("gaussian_noise", sev)
        check(f"severity {sev} shape", imgs.shape == (K, 32, 32, 3), str(imgs.shape))
        check(f"severity {sev} labels align", lab.shape == (K,))
        means.append(float(imgs.mean()))

    print(f"\n  block means: {[round(m, 2) for m in means]}")
    check("block means increase with severity", all(b > a for a, b in zip(means, means[1:])))

    diffs = [round(b - a, 2) for a, b in zip(means, means[1:])]
    check("consecutive blocks differ by ~10", all(abs(d - 10) < 1.5 for d in diffs), str(diffs))

    try:
        data.load_corruption("gaussian_noise", 6)
        check("severity 6 rejected", False)
    except ValueError:
        check("severity 6 rejected", True)


def main():
    print(f"Slicing tests (fake data, K={K}: block s has mean shifted by +10*s)\n")

    real_dir = data.CIFAR10C_DIR
    # ignore_cleanup_errors: on Windows a file numpy has just memory-mapped can
    # still be locked when the directory is removed; the OS clears temp later.
    with tempfile.TemporaryDirectory(prefix="dw_fake_", ignore_cleanup_errors=True) as tmp:
        fake_dir = Path(tmp)
        write_fake(fake_dir, names=["gaussian_noise"], k=K, verbose=False)
        data.CIFAR10C_DIR = fake_dir
        try:
            run_checks(fake_dir)
        finally:
            data.CIFAR10C_DIR = real_dir

    print()
    if FAILURES:
        print(f"{len(FAILURES)} FAILED: {', '.join(FAILURES)}")
        sys.exit(1)
    print("All slicing tests passed.")


if __name__ == "__main__":
    main()
