"""Limitation L3: are the receiver results an artefact of scoring with SSIM?

Re-scores the receiver study (14 held-out Kodak images x 28 (q, r) settings, the same cells as evaluate.py) with
MS-SSIM, GMSD and, when it can be loaded, LPIPS, then asks two questions:
  1. Does the hybrid still beat plain decoding, classical DIP and the plain CNN under each measure
     (mean gain per image, 95% t-interval, Wilcoxon signed-rank with Holm correction, share of cells harmed)?
  2. Do the measures rank settings alike?  Spearman correlation between SSIM and each measure over all
     (image, q, r, receiver) cells.

    python scripts/experiment_metrics.py          # about 10 minutes on 2 cores
Writes outputs/metrics/metrics_cells.csv and metrics.json."""
import os
os.environ.setdefault("OMP_NUM_THREADS", "1")
import json  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from multiprocessing import Pool  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy import stats as SS  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from smartqos_dl import config as C, pipeline as P, perceptual as Q  # noqa: E402

METHODS = ["none", "classical", "dl:D_pure_rgb_full", "hybrid"]
NAMES = {"none": "plain decode", "classical": "classical DIP", "dl:D_pure_rgb_full": "plain CNN", "hybrid": "hybrid"}
_ENH, _LP = {}, None


def one_image(i):
    import cv2
    cv2.setNumThreads(1)
    from smartqos_dl.enhance import Enhancer
    global _LP
    if _LP is None:
        _LP = Q.lpips_model() or False
    img = P.load_rgb(C.kodak_path(i))
    H, W = img.shape[:2]
    rows = []
    for q in C.GRID_Q:
        for r in C.GRID_R:
            _, dec = P.transmit(img, q, r)
            for m in METHODS:
                if m not in _ENH:
                    _ENH[m] = Enhancer(m)
                out = _ENH[m](dec, q, r, (W, H))
                rows.append(dict(image=i, q=q, r=r, method=m, ssim=P.ssim_rgb(img, out), psnr=P.psnr(img, out),
                                 ms_ssim=Q.ms_ssim(img, out), gmsd=Q.gmsd(img, out),
                                 lpips=_LP(img, out) if _LP else np.nan))
    return rows


def holm(p):
    p = np.asarray(p, float)
    o = np.argsort(p)
    adj = np.empty_like(p)
    run = 0.0
    for k, j in enumerate(o):
        run = max(run, (len(p) - k) * p[j])
        adj[j] = min(1.0, run)
    return adj


def main():
    t0 = time.time()
    imgs = C.KODAK_TEST + C.KODAK_EXTRA
    with Pool(os.cpu_count()) as pool:
        rows = [r for part in pool.map(one_image, imgs, chunksize=1) for r in part]
    df = pd.DataFrame(rows)
    out = C.OUT / "metrics"
    out.mkdir(parents=True, exist_ok=True)
    df.to_csv(out / "metrics_cells.csv", index=False)
    measures = {"ssim": 1, "ms_ssim": 1, "gmsd": -1, "psnr": 1}
    if df.lpips.notna().all():
        measures["lpips"] = -1
    piv = {m: df.pivot_table(index=["image", "q", "r"], columns="method", values=m) for m in measures}
    res, ps, keys = {}, [], []
    for m, sign in measures.items():
        res[m] = {}
        for meth in METHODS[1:]:
            for ref in ["none", "classical", "dl:D_pure_rgb_full"]:
                if ref == meth or (ref != "none" and meth != "hybrid"):
                    continue
                d = sign * (piv[m][meth] - piv[m][ref])                # positive = better, for every measure
                per = d.groupby(level="image").mean()
                h = SS.t.ppf(0.975, len(per) - 1) * per.std(ddof=1) / np.sqrt(len(per))
                p = SS.wilcoxon(per, alternative="greater", method="exact").pvalue
                res[m][f"{NAMES[meth]} vs {NAMES[ref]}"] = dict(gain=float(per.mean()), ci95=[float(per.mean() - h), float(per.mean() + h)],
                                                                 wins=int((per > 0).sum()), images=len(per), p=float(p),
                                                                 cells_harmed=float((d < (-0.01 if m == "psnr" else -1e-4)).mean()))
                ps.append(p)
                keys.append((m, f"{NAMES[meth]} vs {NAMES[ref]}"))
    for (m, k), a in zip(keys, holm(ps)):
        res[m][k]["p_holm"] = float(a)
    rank = {m: float(SS.spearmanr(df.ssim, measures[m] * df[m]).statistic) for m in measures if m != "ssim"}
    best = {m: {NAMES[meth]: float(df[df.method == meth][m].mean()) for meth in METHODS} for m in measures}
    summ = dict(images=len(imgs), cells=int(len(df) / len(METHODS)), measures=list(measures), lpips_available="lpips" in measures,
                gains=res, spearman_with_ssim=rank, means=best, seconds=round(time.time() - t0, 1))
    json.dump(summ, open(out / "metrics.json", "w"), indent=1)
    for m in measures:
        print(m, {k: (round(v["gain"], 4), f"{v['wins']}/{v['images']}", f"p_holm {v['p_holm']:.1e}", f"harm {100 * v['cells_harmed']:.0f}%")
                  for k, v in res[m].items()})
    print("Spearman with SSIM:", rank, "| LPIPS:", "yes" if "lpips" in measures else "not available here")


if __name__ == "__main__":
    main()
