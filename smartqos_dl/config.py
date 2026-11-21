"""Project-wide configuration for the receiver-side enhancement study.

Everything that decides *which* images and seeds are used lives here, so a
teammate can swap in the team's exact Kodak split without touching code.
"""
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
def _find(env: str, name: str) -> Path:
    """Env var first, then <project>/<name>, then <project>/../<name>; new downloads go to <project>/<name>."""
    import os
    if os.environ.get(env):
        return Path(os.environ[env])
    for cand in (ROOT / name, ROOT.parent / name):
        if cand.exists():
            return cand
    return ROOT / name


DATA = _find("SMARTQOS_DATA", "data")
PRETRAINED = _find("SMARTQOS_PRETRAINED", "pretrained")
OUT = Path(__import__("os").environ.get("SMARTQOS_OUT", ROOT / "outputs"))
CKPT = OUT / "checkpoints"

MASTER_SEED = 42  # deck slide 17

# ---------------------------------------------------------------- Kodak split
# The deck fixes 10 optimisation images, 6 held-out test images and 3 pilot
# images (subset of the optimisation set) but the slide text does not list
# the IDs.  We draw them once from the master seed.  REPLACE these three lists
# with the team's IDs if they differ; every script reads them from here.
_perm = np.random.default_rng(MASTER_SEED).permutation(np.arange(1, 25))
KODAK_OPT = sorted(int(i) for i in _perm[:10])
KODAK_TEST = sorted(int(i) for i in _perm[10:16])
KODAK_EXTRA = sorted(int(i) for i in _perm[16:])  # 8 images the project never uses
KODAK_PILOT = KODAK_OPT[:3]


def kodak_path(i: int) -> Path:
    p = DATA / "kodak" / f"kodim{i:02d}.png"
    if not p.exists():
        raise FileNotFoundError(f"{p} not found. Download the images first:  python scripts/get_data.py   "
                                f"(or set SMARTQOS_DATA to the folder that contains kodak/).")
    return p


# ------------------------------------------------------- DL training sources
# Non-Kodak images only.  LIVE1 is deliberately excluded: several LIVE1
# references are Kodak photographs (e.g. caps, bikes, parrots).
TRAIN_DIRS_COLOR = ["cbsd68", "mcmaster", "set14", "val20"]
TRAIN_DIRS_GRAY = ["train400"]
DL_VAL_FRACTION = 0.12  # non-Kodak images held out for early stopping

# ------------------------------------------------------------------ grids
GRID_Q = [10, 20, 30, 45, 60, 75, 90]           # plan Day 6
GRID_R = [0.25, 0.5, 0.75, 1.0]                 # plan Day 6
DENSE_Q = [10, 15, 20, 25, 30, 40, 50, 60, 70, 80, 90, 95]
DENSE_R = [0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]
Q_BUCKETS = [(10, 30), (31, 60), (61, 95)]      # plan Day 10
R_BUCKETS = [(0.10, 0.375), (0.375, 0.625), (0.625, 0.875), (0.875, 1.0)]

# Optimiser search space from deck slide 9 (used for training distribution)
Q_RANGE = (10, 95)
R_RANGE = (0.10, 1.00)


def q_bucket(q: int) -> int:
    for k, (lo, hi) in enumerate(Q_BUCKETS):
        if lo <= q <= hi:
            return k
    return 0 if q < Q_BUCKETS[0][0] else len(Q_BUCKETS) - 1


def r_bucket(r: float) -> int:
    for k, (lo, hi) in enumerate(R_BUCKETS):
        if lo <= r < hi or (k == len(R_BUCKETS) - 1 and r >= lo):
            return k
    return 0
