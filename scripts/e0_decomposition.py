"""E0: where is the SSIM lost?  Oracle decomposition on the optimisation images.

For each (image, q, r) of the Day-6 grid:
  base        decode -> INTER_CUBIC (no enhancement)
  lanczos     decode -> Lanczos4
  oracle_Y    base with its luma replaced by the original luma   (ceiling for luma-only enhancers)
  oracle_C    base with its chroma replaced by the original chroma (ceiling for chroma-only enhancers)
  resample    INTER_AREA down + INTER_CUBIC up, no JPEG           (loss from resizing alone)
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from smartqos_dl import config as C, pipeline as P  # noqa: E402


def main():
    rows = []
    for i in C.KODAK_OPT:
        img = P.load_rgb(C.kodak_path(i))
        H, W = img.shape[:2]
        ycc_o = P.rgb2ycc(img)
        for r in C.GRID_R:
            w, h = P.lowres_size(W, H, r)
            if r < 1:
                import cv2
                rs = P.upscale(cv2.resize(img, (w, h), interpolation=cv2.INTER_AREA), (W, H), "cubic")
                s_res = P.ssim_rgb(img, rs)
            else:
                s_res = 1.0
            for q in C.GRID_Q:
                data, dec = P.transmit(img, q, r)
                base = P.restore_baseline(dec, (W, H))
                lan = P.upscale(dec, (W, H), "lanczos")
                ycc_b = P.rgb2ycc(base)
                oy = ycc_b.copy(); oy[..., 0] = ycc_o[..., 0]
                oc = ycc_b.copy(); oc[..., 1:] = ycc_o[..., 1:]
                rows.append(dict(
                    image=i, q=q, r=r, bpp=P.bpp(len(data), W, H),
                    ssim_base=P.ssim_rgb(img, base), psnr_base=P.psnr(img, base),
                    ssim_lanczos=P.ssim_rgb(img, lan),
                    ssim_oracle_Y=P.ssim_rgb(img, P.to_uint8(P.ycc2rgb(oy))),
                    ssim_oracle_C=P.ssim_rgb(img, P.to_uint8(P.ycc2rgb(oc))),
                    ssim_resample_only=s_res))
        print("image", i, "done", flush=True)
    df = pd.DataFrame(rows)
    out = C.OUT / "e0_decomposition.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False)
    g = df.groupby(["r", "q"]).mean(numeric_only=True)
    g["gap_total"] = 1 - g.ssim_base
    g["share_luma"] = (g.ssim_oracle_Y - g.ssim_base) / g.gap_total
    g["share_chroma"] = (g.ssim_oracle_C - g.ssim_base) / g.gap_total
    g["share_resample"] = (1 - g.ssim_resample_only) / g.gap_total
    pd.set_option("display.width", 200)
    print(g[["bpp", "ssim_base", "ssim_lanczos", "ssim_oracle_Y", "ssim_oracle_C", "ssim_resample_only",
             "share_luma", "share_chroma", "share_resample"]].round(3).to_string())


if __name__ == "__main__":
    main()
