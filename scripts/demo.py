"""Viva demo: one Kodak image through the transmitter and every enhancer.
Prints SSIM / PSNR / time and saves a side-by-side crop to outputs/figures/demo.png.

    python scripts/demo.py [image_number] [q] [r]        (default: 1 15 0.5)
"""
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from smartqos_dl import config as C, pipeline as P  # noqa: E402
from smartqos_dl.enhance import Enhancer  # noqa: E402

METHODS = [("none", "No enhancement (cubic)"), ("classical", "Traditional DIP"),
           ("dl:D_pure_rgb_full", "Plain CNN (pure DL)"), ("hybrid", "Hybrid DIP+DL+Opt")]


def main():
    i = int(sys.argv[1]) if len(sys.argv) > 1 else 1
    q = int(sys.argv[2]) if len(sys.argv) > 2 else 15
    r = float(sys.argv[3]) if len(sys.argv) > 3 else 0.5
    img = P.load_rgb(C.kodak_path(i))
    H, W = img.shape[:2]
    data, dec = P.transmit(img, q, r)
    print(f"kodim{i:02d}  q={q}  r={r}  {len(data)} bytes = {P.bpp(len(data), W, H):.3f} bpp  "
          f"(q read back from the JPEG table: {P.estimate_quality(data)})")
    crops = [img]
    for m, label in METHODS:
        e = Enhancer(m)
        e(dec, q, r, (W, H))  # warm-up: first call compiles the network
        t = time.perf_counter()
        out = e(dec, q, r, (W, H))
        ms = (time.perf_counter() - t) * 1e3
        print(f"  {label:24s} SSIM {P.ssim_rgb(img, out):.4f}   PSNR {P.psnr(img, out):5.2f} dB   {ms:5.0f} ms")
        crops.append(out)
    ys, xs = slice(H // 2 - 80, H // 2 + 80), slice(W // 2 - 120, W // 2 + 120)
    strip = np.concatenate([c[ys, xs] for c in crops], axis=1)
    out_f = C.OUT / "figures" / "demo.png"
    out_f.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(strip).resize((strip.shape[1] * 2, strip.shape[0] * 2), Image.NEAREST).save(out_f)
    print("crop strip (original | none | DIP | plain CNN | hybrid) saved to", out_f)


if __name__ == "__main__":
    main()
