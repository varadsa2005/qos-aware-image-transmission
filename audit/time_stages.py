"""Per-image stage costs at Kodak size (768 x 512) and 2K (2040 x 1356): encode/decode, each receiver, SSIM, PSNR.
One thread per stage (OpenCV and BLAS pinned to 1), because the large runs put one worker on each core; run it on an
otherwise idle machine.  Writes results/stage_costs.json.  Needs data/kodak (python scripts/get_data.py) and the tuned
receiver settings in outputs/tuning (python scripts/tune_classical.py, as in the project's normal run)."""
import os
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
import json  # noqa: E402
import resource  # noqa: E402
import time  # noqa: E402

import cv2  # noqa: E402
import _paths  # noqa: E402
from smartqos_dl import config as C, pipeline as P  # noqa: E402
from smartqos_dl.enhance import enhance  # noqa: E402

cv2.setNumThreads(1)


def timed(f, n):
    f()
    s = time.perf_counter()
    for _ in range(n):
        out = f()
    return (time.perf_counter() - s) / n * 1000, out


base = P.load_rgb(C.kodak_path(1))
res = {}
for name, (W, H) in {"kodak_768x512": (768, 512), "div2k_like_2040x1356": (2040, 1356)}.items():
    img = base if W == 768 else cv2.resize(base, (W, H), interpolation=cv2.INTER_CUBIC)
    n = 5 if W == 768 else 2
    q, r = 30, 0.5
    ms_tx, (data, dec) = timed(lambda: P.transmit(img, q, r), n)
    row = dict(pixels=W * H, jpeg_bytes=len(data), transmit_ms=ms_tx)
    for m in ("none", "classical", "hybrid"):
        ms, out = timed(lambda: enhance(dec, q=q, r=r, out_size=(W, H), bgr=False, method=m), n)
        row[f"{m}_ms"] = ms
    row["ssim_ms"], _ = timed(lambda: P.ssim_rgb_fast(img, out), n)
    row["psnr_ms"], _ = timed(lambda: P.psnr(img, out), n)
    res[name] = {k: (round(v, 1) if isinstance(v, float) else v) for k, v in row.items()}
    print(name, res[name], flush=True)
res["threads"] = 1
res["peak_rss_mb"] = round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024 if not __import__("sys").platform == "darwin" else 1024 * 1024), 0)
json.dump(res, open(_paths.RESULTS / "stage_costs.json", "w"), indent=1)
print("peak RSS MB", res["peak_rss_mb"])
