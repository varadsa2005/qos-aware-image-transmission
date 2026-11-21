"""Exact evaluation cache for the optimiser: every (image, q, r, enhancer) on a 12 x 12 grid
of the real pipeline (resize -> JPEG -> decode -> enhance -> SSIM vs original), plus a check of
the interpolated surrogate against exact runs at random off-grid settings.  Resumable."""
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from smartqos_dl import config as C, optimize as O, pipeline as P  # noqa: E402
from smartqos_dl.enhance import Enhancer  # noqa: E402


def run_one(enh, img, q, r):
    H, W = img.shape[:2]
    data, dec = P.transmit(img, int(q), float(r))
    s, t = [], []
    for e in enh:
        t0 = time.perf_counter()
        o = e(dec, int(q), float(r), (W, H))
        t.append((time.perf_counter() - t0) * 1e3)
        s.append(P.ssim_rgb_fast(img, o))
    return P.bpp(len(data), W, H), s, t


def main():
    out = C.OUT / "opt"
    out.mkdir(parents=True, exist_ok=True)
    enh = [Enhancer(m) for m in O.ENH]
    for i in C.KODAK_OPT:
        f = out / f"cache_kodim{i:02d}.npz"
        if f.exists():
            continue
        img = P.load_rgb(C.kodak_path(i))
        run_one(enh, img, 50, 0.5)  # warm-up: compile the network for this image shape
        nq, nr = len(O.Q_GRID), len(O.R_GRID)
        bpp, S, T = np.zeros((nq, nr)), np.zeros((3, nq, nr)), np.zeros((3, nq, nr))
        t0 = time.time()
        for a, q in enumerate(O.Q_GRID):
            for b, r in enumerate(O.R_GRID):
                bpp[a, b], S[:, a, b], T[:, a, b] = run_one(enh, img, q, r)
        np.savez(f, bpp=bpp, ssim=S, ms=T)
        print(f"kodim{i:02d} cached in {time.time() - t0:.0f}s", flush=True)
    Z = [np.load(out / f"cache_kodim{i:02d}.npz") for i in C.KODAK_OPT]
    np.savez(out / "cache_opt.npz", q=O.Q_GRID, r=O.R_GRID, images=np.array(C.KODAK_OPT),
             bpp=np.stack([z["bpp"] for z in Z]), ssim=np.stack([z["ssim"] for z in Z], 1),
             ms=np.stack([z["ms"] for z in Z], 1))
    sur = O.Surrogate(out / "cache_opt.npz")
    rng = np.random.default_rng(C.MASTER_SEED)
    err = {m: [] for m in O.ENH}
    berr = []
    for k, i in enumerate(C.KODAK_OPT[:2]):
        img = P.load_rgb(C.kodak_path(i))
        for _ in range(20):
            q, r = int(rng.integers(10, 96)), float(np.round(rng.uniform(0.10, 1.0), 2))
            b, s, _ = run_one(enh, img, q, r)
            for e, m in enumerate(O.ENH):
                ss, bb, _ = sur.per_image([q], [r], [e])
                err[m].append(abs(ss[0, k] - s[e]))
            berr.append(abs(bb[0, k] / b - 1))
    res = dict(points=40, ssim_mae={m: float(np.mean(v)) for m, v in err.items()},
               ssim_max={m: float(np.max(v)) for m, v in err.items()}, bpp_rel_err_mean=float(np.mean(berr)),
               bpp_rel_err_max=float(np.max(berr)))
    json.dump(res, open(out / "surrogate_validation.json", "w"), indent=1)
    print(res)


if __name__ == "__main__":
    main()
