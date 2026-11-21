"""Held-out evaluation on Kodak images never used for tuning or training:
the 6 project test images plus the 8 images the project never uses (14 total).

Main methods run on the 56-cell EVAL grid (contains the Day-6 grid) so rate-quality
frontiers can be built; ablations run on the Day-6 grid; DnCNN-3 (seconds per
image on one core) runs on 8 cells of the 6 test images.  Scores use the float32
SSIM (within 1e-7 of skimage)."""
import sys
import time
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from smartqos_dl import config as C, enhance as E, pipeline as P  # noqa: E402

EVAL_Q = [10, 15, 20, 30, 45, 60, 75, 90]
EVAL_R = [0.25, 0.375, 0.5, 0.625, 0.75, 0.875, 1.0]
MAIN = ["none", "classical", "dl:D_pure_rgb_full", "hybrid"]
ABL = ["dl:D_pure_rgb", "dl:A1_y_plain", "dl:A3_y_cond_grid", "dl:A4_y_cond_grid_ssim", "dl:H_core",
       "dl:A5_ycc_cond_grid_ssim"]
DN_CELLS = [(10, 0.5), (30, 0.5), (10, 1.0), (30, 1.0), (60, 1.0)]


def main():
    out_f = C.OUT / "eval_results.csv"
    done = set(pd.read_csv(out_f)["image"].unique()) if out_f.exists() else set()
    enh = {m: E.Enhancer(m) for m in MAIN + ABL + ["dncnn3"]}
    sets = [("test", i) for i in C.KODAK_TEST] + [("extra", i) for i in C.KODAK_EXTRA]
    for sname, i in sets:
        if i in done:
            continue
        img = P.load_rgb(C.kodak_path(i)); H, W = img.shape[:2]
        rows, t0 = [], time.time()
        for r in EVAL_R:
            for q in EVAL_Q:
                data, dec = P.transmit(img, q, r)
                grid = q in C.GRID_Q and r in C.GRID_R
                methods = MAIN + (ABL if grid else []) + (["dncnn3"] if sname == "test" and (q, r) in DN_CELLS else [])
                for m in methods:
                    t = time.perf_counter()
                    o = enh[m](dec, q, r, (W, H))
                    ms = (time.perf_counter() - t) * 1e3
                    rows.append(dict(image=i, set=sname, q=q, r=r, n_bytes=len(data), bpp=P.bpp(len(data), W, H),
                                     method=m, ssim=P.ssim_rgb_fast(img, o), psnr=P.psnr(img, o), ms=ms, grid=grid))
        pd.DataFrame(rows).to_csv(out_f, mode="a", index=False, header=not out_f.exists())
        print(f"image {i} ({sname}) {time.time()-t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
