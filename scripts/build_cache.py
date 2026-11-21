"""Enhanced-SSIM cache for the teammate's NSGA-II (plan Day 11).

The optimiser searches q in 10..95 and r in 0.10..1.00 (86 x 91 = 7,826 points per image).
Running the enhancer on every point costs ~0.2-0.3 s each on one core, about 7 h for 16
images.  The SSIM *gain* is a smooth function of (q, r), so we compute it on a coarse grid
and interpolate bilinearly; bytes, bpp and the unenhanced SSIM keep coming from the team's
exact cache.  Cache key = (image, q, r, enhancer, params-hash), as the plan specifies.

  python scripts/build_cache.py build [method]     # all 16 project images
  python scripts/build_cache.py validate IMAGE N   # interpolation error at N random points
"""
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from smartqos_dl import config as C, enhance as E, pipeline as P  # noqa: E402

COARSE_Q = [10, 15, 20, 25, 30, 40, 50, 60, 70, 80, 90, 95]
COARSE_R = [0.10, 0.15, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]
CACHE = C.OUT / "cache"


def params_hash(method):
    h = hashlib.sha256(method.encode())
    for f in [C.CKPT / "H_core.npz", C.OUT / "tuning" / "hybrid_params.json", C.OUT / "tuning" / "classical_params.json"]:
        if f.exists():
            h.update(f.read_bytes())
    return h.hexdigest()[:12]


def exact_gain(enh, img, q, r):
    H, W = img.shape[:2]
    _, dec = P.transmit(img, q, r)
    base = P.restore_baseline(dec, (W, H))
    return P.ssim_rgb_fast(img, enh(dec, q, r, (W, H))) - P.ssim_rgb_fast(img, base)


def build_image(i, method="hybrid"):
    enh = E.Enhancer(method)
    img = P.load_rgb(C.kodak_path(i))
    G = np.array([[exact_gain(enh, img, q, r) for r in COARSE_R] for q in COARSE_Q])
    CACHE.mkdir(parents=True, exist_ok=True)
    key = f"kodim{i:02d}_{method}_{params_hash(method)}"
    np.savez(CACHE / f"{key}.npz", gain=G, q=COARSE_Q, r=COARSE_R)
    return G


def interp_gain(G, q, r):
    qi = np.clip(np.searchsorted(COARSE_Q, q) - 1, 0, len(COARSE_Q) - 2)
    ri = np.clip(np.searchsorted(COARSE_R, r) - 1, 0, len(COARSE_R) - 2)
    tq = (q - COARSE_Q[qi]) / (COARSE_Q[qi + 1] - COARSE_Q[qi])
    tr = (r - COARSE_R[ri]) / (COARSE_R[ri + 1] - COARSE_R[ri])
    return ((1 - tq) * (1 - tr) * G[qi, ri] + tq * (1 - tr) * G[qi + 1, ri]
            + (1 - tq) * tr * G[qi, ri + 1] + tq * tr * G[qi + 1, ri + 1])


def enhanced_ssim(ssim_base_exact, G, q, r):
    """What the optimiser calls: exact unenhanced SSIM + interpolated gain."""
    return ssim_base_exact + interp_gain(G, q, r)


if __name__ == "__main__":
    if sys.argv[1] == "build":
        m = sys.argv[2] if len(sys.argv) > 2 else "hybrid"
        for i in C.KODAK_OPT + C.KODAK_TEST:
            build_image(i, m); print("cached", i, flush=True)
    elif sys.argv[1] == "validate":
        i, n = int(sys.argv[2]), int(sys.argv[3])
        G = build_image(i)
        enh, img = E.Enhancer("hybrid"), P.load_rgb(C.kodak_path(i))
        rng = np.random.default_rng(C.MASTER_SEED)
        err = []
        for _ in range(n):
            q, r = int(rng.integers(10, 96)), float(np.round(rng.uniform(0.10, 1.0), 2))
            err.append(interp_gain(G, q, r) - exact_gain(enh, img, q, r))
        err = np.abs(err)
        res = dict(image=i, n=n, mae=float(err.mean()), max_err=float(err.max()),
                   coarse_points=len(COARSE_Q) * len(COARSE_R), full_points=86 * 91)
        json.dump(res, open(C.OUT / "results" / "cache_validation.json", "w"), indent=1)
        print(res)
