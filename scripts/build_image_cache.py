"""Exact image-side cache for Level 1: every optimisation image at every sender setting and receiver.

Grid: q = 10, 15, ..., 95 (18 values) x r = 0.20, 0.25, ..., 1.00 (17 values) x receiver in {none, classical,
hybrid}.  For each cell: JPEG bytes, SSIM and PSNR against the original, receiver CPU time (one thread).
No interpolation is used afterwards: Level 1 only chooses among settings that were measured.

    python scripts/build_image_cache.py                       # optimisation split of the sandbox profile
    python scripts/build_image_cache.py --profile full --workers 8
Writes outputs/cache/image_cache_<profile>.npz (47 minutes for 50 images on 2 cores)."""
import os
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("XLA_FLAGS", "--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1")
import argparse  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from multiprocessing import Pool  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from smartqos_dl import config as C, datasets as D, level1 as L1, pipeline as P  # noqa: E402


def one(row):
    import cv2
    cv2.setNumThreads(1)
    from smartqos_dl.enhance import enhance
    img = D.load(row)
    H, W = img.shape[:2]
    nq, nr, ne = len(L1.QG), len(L1.RG), len(L1.ENH)
    ssim, psnr, ms = np.zeros((nq, nr, ne)), np.zeros((nq, nr, ne)), np.zeros((nq, nr, ne))
    nbytes = np.zeros((nq, nr))
    for a, q in enumerate(L1.QG):
        for b, r in enumerate(L1.RG):
            data, dec = P.transmit(img, int(q), float(r))
            nbytes[a, b] = len(data)
            for e, m in enumerate(L1.ENH):
                t0 = time.process_time()
                out = enhance(dec, q=int(q), r=float(r), out_size=(W, H), bgr=False, method=m)
                ms[a, b, e] = (time.process_time() - t0) * 1000.0
                ssim[a, b, e] = P.ssim_rgb(img, out)
                psnr[a, b, e] = P.psnr(img, out)
    return row["id"], W * H, nbytes, ssim, psnr, ms


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--profile", default="sandbox")
    ap.add_argument("--split", default="optimisation")
    ap.add_argument("--workers", type=int, default=os.cpu_count())
    a = ap.parse_args()
    rows = [r for _, r in D.images(a.split, a.profile).iterrows()]
    t0 = time.time()
    with Pool(a.workers) as pool:
        res = []
        for k, x in enumerate(pool.imap(one, rows)):
            res.append(x)
            print(f"{k + 1}/{len(rows)} {x[0]} ({time.time() - t0:.0f} s)", flush=True)
    out = C.OUT / "cache"
    out.mkdir(parents=True, exist_ok=True)
    name = f"image_cache_{a.profile}.npz" if a.split == "optimisation" else f"image_cache_{a.profile}_{a.split}.npz"
    np.savez_compressed(out / name, ids=np.array([x[0] for x in res]), pixels=np.array([x[1] for x in res]),
                        bytes=np.stack([x[2] for x in res]), ssim=np.stack([x[3] for x in res]),
                        psnr=np.stack([x[4] for x in res]), cpu_ms=np.stack([x[5] for x in res]),
                        q=L1.QG, r=L1.RG, enhancers=np.array(L1.ENH))
    print(f"saved {out / name}: {len(res)} images x {len(L1.QG) * len(L1.RG)} settings x {len(L1.ENH)} receivers "
          f"in {time.time() - t0:.0f} s")
