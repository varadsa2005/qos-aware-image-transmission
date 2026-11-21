"""Tune the hybrid's classical post-processing per (q-bucket, r-bucket) on the 10
optimisation images only (same buckets and objective as the classical tuning):
alpha (blend of the network's luma correction) -> unsharp -> guided chroma -> alpha."""
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from smartqos_dl import config as C, enhance as E, pipeline as P, train as T  # noqa: E402

ALPHA = [0.5, 0.75, 1.0, 1.15, 1.3]
USM = [(1.0, 0.0), (0.8, 0.2), (1.2, 0.2), (1.2, 0.4), (2.0, 0.2), (2.0, 0.4)]
CHROMA = [(3, 0.0), (2, 25.0), (3, 100.0), (4, 400.0)]


def main(ckpt="H_core", tag=""):
    """ckpt: network checkpoint to tune for; tag: suffix for the output files (e.g. "_lam0.3")."""
    if not tag and not (C.CKPT / "D_pure_rgb_full.npz").exists():  # equal-budget pure-DL baseline, trained first
        import subprocess
        subprocess.run([sys.executable, str(Path(__file__).parent / "train_dl.py"), "full"], check=True)
    params, cfg, _ = T.load(C.CKPT / f"{ckpt}.npz")
    imgs = {i: P.load_rgb(C.kodak_path(i)) for i in C.KODAK_OPT}
    cells = [(i, q, r) for i in C.KODAK_OPT for q in C.GRID_Q for r in C.GRID_R]
    buckets = {}
    for c in cells:
        buckets.setdefault((C.q_bucket(c[1]), C.r_bucket(c[2])), []).append(c)
    out = C.OUT / "tuning"; out.mkdir(parents=True, exist_ok=True)
    done_f = out / f"hybrid_buckets{tag}.jsonl"
    done = {json.loads(l)["bucket"]: json.loads(l) for l in open(done_f)} if done_f.exists() else {}
    t0 = time.time()
    for bkey, bcells in sorted(buckets.items()):
        key = f"{bkey[0]}_{bkey[1]}"
        if key in done:
            continue
        cache = []
        for (i, q, r) in bcells:
            img = imgs[i]; H, W = img.shape[:2]
            _, dec = P.transmit(img, q, r)
            b = P.restore_baseline(dec, (W, H))
            ycc_dl, base = T.restore_ycc(params, cfg, dec, q, r, (W, H), return_base=True)
            cache.append((img, ycc_dl, base[..., 0].copy(), P.ssim_rgb_fast(img, b), P.psnr(img, b)))
        cur = dict(alpha=1.0, usm_sigma=1.0, usm_amount=0.0, chroma_radius=3, chroma_eps=0.0)
        log = []
        for stage in ["alpha", "usm", "chroma", "alpha"]:
            opts = {"alpha": ALPHA, "usm": USM, "chroma": CHROMA}[stage]
            g = np.zeros((len(opts), 2))
            for img, ycc_dl, yb, s0, p0 in cache:
                for k, o in enumerate(opts):
                    p = dict(cur)
                    if stage == "alpha":
                        p["alpha"] = o
                    elif stage == "usm":
                        p["usm_sigma"], p["usm_amount"] = o
                    else:
                        p["chroma_radius"], p["chroma_eps"] = o
                    o_img = E.hybrid_post(ycc_dl, yb, p)
                    g[k] += (P.ssim_rgb_fast(img, o_img) - s0, P.psnr(img, o_img) - p0)
            g /= len(cache)
            best = int(np.argmax(g[:, 0]))
            best = max([k for k in range(len(opts)) if g[k, 0] >= g[best, 0] - 1e-4], key=lambda k: g[k, 1])
            o = opts[best]
            if stage == "alpha":
                cur["alpha"] = o
            elif stage == "usm":
                cur["usm_sigma"], cur["usm_amount"] = o
            else:
                cur["chroma_radius"], cur["chroma_eps"] = o
            log += [dict(qb=bkey[0], rb=bkey[1], stage=stage, option=str(oo), dssim=g[k, 0], dpsnr=g[k, 1],
                         chosen=k == best) for k, oo in enumerate(opts)]
        with open(done_f, "a") as f:
            f.write(json.dumps(dict(bucket=key, params=cur, dssim=float(g[best, 0]), dpsnr=float(g[best, 1]),
                                    n_cells=len(bcells))) + "\n")
        lp = out / f"hybrid_tuning_log{tag}.csv"
        pd.DataFrame(log).to_csv(lp, index=False, mode="a", header=not lp.exists())
        print(f"bucket {bkey}: {cur} gain {g[best,0]:+.4f} SSIM {g[best,1]:+.3f} dB [{time.time()-t0:.0f}s]", flush=True)
    done = {json.loads(l)["bucket"]: json.loads(l) for l in open(done_f)}
    json.dump({k: v["params"] for k, v in done.items()}, open(out / f"hybrid_params{tag}.json", "w"), indent=1)


if __name__ == "__main__":
    main(*sys.argv[1:3])
