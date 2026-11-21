"""Repair experiment (hypothesis H1, contribution C1): what is the received image worth when slices are lost?

Every method gets the same received data (same JPEG, same lost slices), so bits are equal by construction:
    grey               no concealment: lost slices stay mid-grey
    linear             classical concealment (interpolation between the rows above and below)
    telea              classical inpainting (OpenCV, Telea)
    slicenet_nomask    the CNN without the loss mask (H1's control)
    slicenet           loss-aware repair
Each is followed by the project's hybrid enhancer and scored against the original at full size.

Loss cases: independent slice loss at 5, 10 and 20%; bursts (mean length 2 slices) at 10%; a deadline that cuts
the last 25% of a spread-order stream.  At least one slice is lost in every case.
Sender settings (q, r, k): (40, 1.0, 1), (60, 0.75, 1), (30, 1.0, 2); validation images get all three, test
images one each in rotation.

    python scripts/experiment_repair.py --split validation
    python scripts/experiment_repair.py --split test
Writes outputs/repair/repair_<split>.csv and repair_<split>.json."""
import os
os.environ.setdefault("OMP_NUM_THREADS", "1")
import argparse  # noqa: E402
import json  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
import zlib  # noqa: E402
from multiprocessing import Pool  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from smartqos_dl import config as C, datasets as D, statx as X  # noqa: E402

SETTINGS = [(40, 1.0, 1), (60, 0.75, 1), (30, 1.0, 2)]
CASES = [("independent 5%", "independent", 0.05), ("independent 10%", "independent", 0.10),
         ("independent 20%", "independent", 0.20), ("bursts 10%", "burst", 0.10), ("deadline cut 25%", "deadline", 0.25)]
METHODS = ["grey", "linear", "telea", "slicenet_nomask", "slicenet"]


def pattern(n, kind, rate, rng):
    """Boolean per slice: True = received."""
    from smartqos_dl import jpegslices as J
    have = np.ones(n, bool)
    if kind == "independent":
        have = rng.random(n) >= rate
    elif kind == "burst":
        p_bg = 0.5                                   # mean burst length 2
        p_gb = rate * p_bg / (1.0 - rate)
        bad = False
        for i in range(n):
            bad = (rng.random() >= p_bg) if bad else (rng.random() < p_gb)
            have[i] = not bad
    else:
        have[J.spread_order(n)[n - int(np.ceil(rate * n)):]] = False
    if have.all():
        have[rng.integers(0, n)] = False
    if not have.any():
        have[rng.integers(0, n)] = True
    return have


def one(job):
    import cv2
    cv2.setNumThreads(1)
    from smartqos_dl import conceal as K, jpegslices as J, pipeline as P
    from smartqos_dl.enhance import enhance
    row, settings = job
    img = D.load(row)
    H, W = img.shape[:2]
    rng = np.random.default_rng([C.MASTER_SEED, zlib.crc32(row["id"].encode())])     # same losses on every run
    out = []
    for q, r, k in settings:
        w, h = P.lowres_size(W, H, r)
        small = img if (w, h) == (W, H) else cv2.resize(img, (w, h), interpolation=cv2.INTER_AREA)
        p = J.parse(J.encode(small, q, k))
        if p.n < 4:
            continue
        final = lambda dec: enhance(dec, q=q, r=r, out_size=(W, H), bgr=False, method="hybrid")  # noqa: E731
        full, _ = J.decode_partial(p, np.ones(p.n, bool))
        ref = final(full)
        rec0 = dict(id=row["id"], source=row["source"], q=q, r=r, k=k, slices=p.n,
                    ssim_no_loss=P.ssim_rgb(img, ref), psnr_no_loss=P.psnr(img, ref))
        for label, kind, rate in CASES:
            have = pattern(p.n, kind, rate, rng)
            dec, lost = J.decode_partial(p, have)
            rec = dict(rec0, case=label, lost_share=float(lost.mean()))
            for m in METHODS:
                if m == "telea":
                    mask = np.repeat(lost[:, None], dec.shape[1], 1).astype(np.uint8) * 255
                    rep = cv2.inpaint(dec, mask, 3, cv2.INPAINT_TELEA)
                else:
                    rep = K.repair(dec, lost, q, m)
                res = final(rep)
                rec[f"ssim_{m}"] = P.ssim_rgb(img, res)
                rec[f"psnr_{m}"] = P.psnr(img, res)
            out.append(rec)
    return out


def summarise(df):
    res = {}
    for label, _, _ in CASES + [("all cases", None, None)]:
        d = df if label == "all cases" else df[df.case == label]
        g = d.groupby("id").mean(numeric_only=True)             # one value per image
        row = dict(images=int(len(g)), lost_share=float(g.lost_share.mean()), ssim_no_loss=float(g.ssim_no_loss.mean()))
        for m in METHODS:
            row[f"ssim_{m}"] = float(g[f"ssim_{m}"].mean())
            row[f"psnr_{m}"] = float(g[f"psnr_{m}"].mean())
        row["slicenet_vs_linear"] = X.paired(g.ssim_slicenet, g.ssim_linear)
        row["slicenet_vs_telea"] = X.paired(g.ssim_slicenet, g.ssim_telea)
        row["slicenet_vs_nomask"] = X.paired(g.ssim_slicenet, g.ssim_slicenet_nomask)
        row["psnr_slicenet_vs_linear"] = X.paired(g.psnr_slicenet, g.psnr_linear)
        res[label] = row
    for key in ("slicenet_vs_linear", "slicenet_vs_telea", "slicenet_vs_nomask"):
        adj = X.holm([res[c[0]][key]["wilcoxon_p"] for c in CASES])
        for c, p in zip(CASES, adj):
            res[c[0]][key]["holm_p"] = p
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="validation")
    ap.add_argument("--profile", default="sandbox")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--workers", type=int, default=os.cpu_count())
    a = ap.parse_args()
    rows = [r for _, r in D.images(a.split, a.profile).iterrows()]
    if a.limit:
        rows = rows[:a.limit]
    jobs = [(r, SETTINGS if a.split == "validation" else [SETTINGS[i % len(SETTINGS)]]) for i, r in enumerate(rows)]
    t0, recs = time.time(), []
    with Pool(a.workers) as pool:
        for k, part in enumerate(pool.imap(one, jobs, chunksize=4)):
            recs += part
            if (k + 1) % 50 == 0:
                print(f"{k + 1}/{len(jobs)} images ({time.time() - t0:.0f} s)", flush=True)
    df = pd.DataFrame(recs)
    out = C.OUT / "repair"
    out.mkdir(parents=True, exist_ok=True)
    df.to_csv(out / f"repair_{a.split}.csv", index=False)
    res = summarise(df)
    by_source = {s: float((g.ssim_slicenet - g.ssim_linear).mean()) for s, g in df.groupby("source")}
    json.dump(dict(split=a.split, images=int(df.id.nunique()), cases=int(len(df)), seconds=round(time.time() - t0, 1),
                   settings=SETTINGS, results=res, slicenet_minus_linear_by_source=by_source),
              open(out / f"repair_{a.split}.json", "w"), indent=1)
    for label, r in res.items():
        v = r["slicenet_vs_linear"]
        print(f"{label:17s} lost {100 * r['lost_share']:4.1f}% | grey {r['ssim_grey']:.4f} linear {r['ssim_linear']:.4f} "
              f"telea {r['ssim_telea']:.4f} no-mask {r['ssim_slicenet_nomask']:.4f} SliceNet {r['ssim_slicenet']:.4f} "
              f"(no loss {r['ssim_no_loss']:.4f}) | SliceNet - linear {v['diff']:+.4f} [{v['ci95'][0]:+.4f}, {v['ci95'][1]:+.4f}] "
              f"p {v.get('holm_p', v['wilcoxon_p']):.1e}, worse on {100 * v['worse_share']:.0f}%")


if __name__ == "__main__":
    main()
