"""Generate fake CIFAR-10-C files with the real shapes, for the slicing test.

Not part of the study. Each severity block is the same random base images shifted
by +10*s, so a block's mean identifies which severity it is.

Writes only to a directory given explicitly, and refuses anywhere under data/:
the real CIFAR-10-C files live there and fake ones would overwrite them silently.
test_slicing.py calls write_fake() with a temporary directory, so running the
test never needs this script by hand.

    python tests/make_fake_data.py <out_dir>
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import numpy as np

from config import DATA_DIR, IMAGES_PER_SEVERITY

FAKE = ["gaussian_noise", "defocus_blur", "brightness"]


def write_fake(out_dir, names=FAKE, k=IMAGES_PER_SEVERITY, verbose=True):
    """Write fake <name>.npy files and labels.npy into out_dir, K rows per severity."""
    out_dir = Path(out_dir).resolve()
    if out_dir.is_relative_to(DATA_DIR.resolve()):
        raise SystemExit(f"refusing to write fake data under {DATA_DIR}: real data lives there")
    out_dir.mkdir(parents=True, exist_ok=True)

    rng = np.random.default_rng(0)
    labels = rng.integers(0, 10, size=k).astype(np.int64)
    np.save(out_dir / "labels.npy", labels)

    # Headroom up to 255 so the per-severity +10 shift is not lost to clipping,
    # which would make the slicing test measure saturation instead of offsets.
    base = rng.integers(0, 180, size=(k, 32, 32, 3), dtype=np.uint8)

    for name in names:
        blocks = []
        for sev in range(1, 6):
            # Tag each severity block with a recognisable mean shift, so the
            # slicing can be verified: block s has mean roughly base_mean + 10*s.
            shifted = np.clip(base.astype(np.int16) + 10 * sev, 0, 255).astype(np.uint8)
            blocks.append(shifted)
        arr = np.concatenate(blocks, axis=0)
        assert arr.shape == (5 * k, 32, 32, 3), arr.shape
        np.save(out_dir / f"{name}.npy", arr)
        if verbose:
            print(f"wrote {name}.npy  {arr.shape}  {arr.nbytes / 1e6:.0f} MB")

    if verbose:
        print(f"wrote labels.npy  {labels.shape}  to {out_dir}")


if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit("usage: make_fake_data.py <out_dir>   (any directory outside data/)")
    write_fake(sys.argv[1])
