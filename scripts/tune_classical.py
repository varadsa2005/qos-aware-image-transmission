"""Plan Day 10, extended to (q-bucket x r-bucket): tune the classical enhancer on the
10 optimisation images only, by coordinate descent over deblock / sharpen / chroma.
Objective: mean SSIM gain over the bucket's cells; PSNR gain breaks near-ties."""
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from smartqos_dl import classical as K, config as C, pipeline as P  # noqa: E402

DEBLOCK = [("none", 0.0), ("bilateral", 10.0), ("bilateral", 20.0), ("bilateral", 35.0),
           ("nlm", 4.0), ("nlm", 7.0), ("nlm", 10.0)]
USM = [(1.0, 0.0)] + [(s, a) for s in (0.8, 1.2, 2.0) for a in (0.3, 0.6, 1.0, 1.5)]
CHROMA = [(3, 0.0), (2, 25.0), (3, 100.0), (4, 400.0)]


def main():
    imgs = {i: P.load_rgb(C.kodak_path(i)) for i in C.KODAK_OPT}
    cells = [(i, q, r) for i in C.KODAK_OPT for q in C.GRID_Q for r in C.GRID_R]
    base = {}
    for (i, q, r) in cells:
        img = imgs[i]; H, W = img.shape[:2]
        _, dec = P.transmit(img, q, r)
        out = P.restore_baseline(dec, (W, H))
        base[(i, q, r)] = (P.ssim_rgb_fast(img, out), P.psnr(img, out))
    buckets = {}
    for c in cells:
        buckets.setdefault((C.q_bucket(c[1]), C.r_bucket(c[2])), []).append(c)
    outdir = C.OUT / "tuning"
    outdir.mkdir(parents=True, exist_ok=True)
    done_f = outdir / "classical_buckets.jsonl"
    done = {}
    if done_f.exists():
        for line in open(done_f):
            d = json.loads(line); done[d["bucket"]] = d
    params = {k: v["params"] for k, v in done.items()}
    t0 = time.time()
    for bkey, bcells in sorted(buckets.items()):
        if f"{bkey[0]}_{bkey[1]}" in done:
            continue
        log = []
        cur = dict(deblock="none", strength=0.0, interp="lanczos", usm_sigma=1.0, usm_amount=0.0,
                   chroma_radius=3, chroma_eps=0.0)
        for stage in ["deblock", "usm", "chroma", "deblock"]:
            opts = {"deblock": DEBLOCK, "usm": USM, "chroma": CHROMA}[stage]
            gains = np.zeros((len(opts), 2))
            for (i, q, r) in bcells:
                img = imgs[i]; H, W = img.shape[:2]
                _, dec = P.transmit(img, q, r)
                if stage != "deblock":
                    up = K.deblock_and_upscale(dec, (W, H), cur["deblock"], cur["strength"], cur["interp"])
                for k, o in enumerate(opts):
                    p = dict(cur)
                    if stage == "deblock":
                        p["deblock"], p["strength"] = o
                        up = K.deblock_and_upscale(dec, (W, H), p["deblock"], p["strength"], p["interp"])
                    elif stage == "usm":
                        p["usm_sigma"], p["usm_amount"] = o
                    else:
                        p["chroma_radius"], p["chroma_eps"] = o
                    out = K.finish(up, p["usm_sigma"], p["usm_amount"], p["chroma_eps"], p["chroma_radius"])
                    s0, p0 = base[(i, q, r)]
                    gains[k] += (P.ssim_rgb_fast(img, out) - s0, P.psnr(img, out) - p0)
            gains /= len(bcells)
            best = int(np.argmax(gains[:, 0]))
            near = [k for k in range(len(opts)) if gains[k, 0] >= gains[best, 0] - 1e-4]
            best = max(near, key=lambda k: gains[k, 1])
            o = opts[best]
            if stage == "deblock":
                cur["deblock"], cur["strength"] = o
            elif stage == "usm":
                cur["usm_sigma"], cur["usm_amount"] = o
            else:
                cur["chroma_radius"], cur["chroma_eps"] = o
            for k, oo in enumerate(opts):
                log.append(dict(qb=bkey[0], rb=bkey[1], stage=stage, option=str(oo),
                                dssim=gains[k, 0], dpsnr=gains[k, 1], chosen=(k == best)))
        params[f"{bkey[0]}_{bkey[1]}"] = cur
        with open(done_f, "a") as f:
            f.write(json.dumps(dict(bucket=f"{bkey[0]}_{bkey[1]}", params=cur, dssim=float(gains[best, 0]),
                                    dpsnr=float(gains[best, 1]), n_cells=len(bcells))) + "\n")
        logp = outdir / "classical_tuning_log.csv"
        pd.DataFrame(log).to_csv(logp, index=False, mode="a", header=not logp.exists())
        print(f"bucket {bkey}: {cur}  gain {gains[best,0]:+.4f} SSIM {gains[best,1]:+.3f} dB  "
              f"[{time.time()-t0:.0f}s]", flush=True)
    json.dump(params, open(outdir / "classical_params.json", "w"), indent=1)


if __name__ == "__main__":
    main()
