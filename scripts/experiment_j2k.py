"""Upgrade: JPEG 2000 as a second codec, chosen per image.

Three senders, each choosing per image with the same rule, tables and transport (UDP selective repeat):
    JPEG        the project's content-aware JPEG choice (q, r, receiver incl. QRNet)
    JPEG 2000   the same rule over JPEG 2000 settings (compression ratio k, resize r; cubic upscaling)
    Auto        per image, whichever of the two choices promises the higher expected SSIM (j2k.choose_codec)
in two regimes, at S0's own deadline D:
    budget      each image may use at most what S0 spends on it (the strict, fair setting of experiment_limits)
    bits free   deadline only
and the budget regime again at D/2.  The same 60 held-out test images x 4 NS-3 seeds on all 10 networks, link
told (so that only the codec differs).  A JPEG 2000 file counts only when it arrives complete by the deadline.

    NS3_DIR=... python scripts/experiment_j2k.py --cache-only   # quality cache on the 50 optimisation images
    NS3_DIR=... python scripts/experiment_j2k.py                # cache + experiment, about 25 minutes on 2 cores
Writes outputs/j2k/cache_sandbox.npz, j2k.json and j2k_systems.csv."""
import os
os.environ.setdefault("OMP_NUM_THREADS", "1")
import argparse  # noqa: E402
import json  # noqa: E402
import sys  # noqa: E402
import tempfile  # noqa: E402
import time  # noqa: E402
from multiprocessing import Pool  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from smartqos_dl import config as C, datasets as D, j2k as K, level2 as L2, netsim as N  # noqa: E402
from smartqos_dl import statx as X, systems as S  # noqa: E402
from experiment_e2e import PER_SOURCE, merge, per_image, test_images  # noqa: E402
from experiment_limits import image_budget, s0_ratio  # noqa: E402

OUT = C.OUT / "j2k"


def cache_one(row):
    import cv2
    cv2.setNumThreads(1)
    img = D.load(row)
    s = np.zeros((len(K.KG), len(K.RG), 4))
    for a, k in enumerate(K.KG):
        for b, r in enumerate(K.RG):
            s[a, b] = K.score(img, k, r)
    return row["id"], img.shape[0] * img.shape[1], s


def build_cache():
    rows = [r for _, r in D.images("optimisation", "sandbox").iterrows()]
    t0 = time.time()
    with Pool(os.cpu_count()) as pool:
        res = pool.map(cache_one, rows, chunksize=1)
    s = np.stack([x[2] for x in res])
    OUT.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(K.CACHE, ids=np.array([x[0] for x in res]), pixels=np.array([x[1] for x in res], float),
                        k=K.KG, r=K.RG, ssim=s[..., 0], psnr=s[..., 1], bytes=s[..., 2], cpu_ms=s[..., 3])
    print(f"JPEG 2000 cache: {len(res)} images x {len(K.KG)} k x {len(K.RG)} r in {time.time() - t0:.0f} s", flush=True)


def eval_j2k(name, images, picks, seeds, Dl):
    rows, true = [], []
    with tempfile.TemporaryDirectory() as td:
        for i, ((_, img), p) in enumerate(zip(images, picks)):
            ss, _, nb, _ = K.score(img, p["k"], p["r"])
            true.append(ss)
            for s in seeds:
                rows.append(dict(bytes=nb, payload=p["payload"], window=p["window"], retries=p["retries"], run=s,
                                 report=f"{td}/r_{i}_{s}.txt"))
        df = N.sweep(N.network(name), rows, workers=1)
        ssim, bpp = [], []
        for n, row in enumerate(rows):
            img = images[n // len(seeds)][1]
            ok = bool(df.complete[n]) and float(df.rx_complete_ms[n]) <= Dl
            ssim.append(true[n // len(seeds)] if ok else 0.0)
            rep = N.read_report(row["report"])
            per = rep["length"] + N.DATA_HDR + N.LOWER
            wire = sum(int(per[j]) * int((np.asarray(t) <= Dl).sum()) for j, t in enumerate(rep["tx_ms"]))
            bpp.append(wire * 8.0 / (img.shape[0] * img.shape[1]))
    return dict(ssim=np.array(ssim), bpp=np.array(bpp))


def run_system(name, images, chooser, seeds, Dl, codec_of):
    """chooser(i, img) -> pick (JPEG pick from systems, or a JPEG 2000 pick)."""
    picks = [chooser(i, img) for i, (_, img) in enumerate(images)]
    jpeg_idx = [i for i, p in enumerate(picks) if codec_of(p) == "jpeg"]
    k_idx = [i for i, p in enumerate(picks) if codec_of(p) == "j2k"]
    out = [None] * len(images)
    for i in jpeg_idx:
        e1 = L2.Evaluator(name, [images[i]], seeds=seeds)
        out[i] = e1.evaluate(L2.level1_as_level2(picks[i]), deadline_ms=Dl, strict=True)
    if k_idx:
        r = eval_j2k(name, [images[i] for i in k_idx], [picks[i] for i in k_idx], seeds, Dl)
        n = len(seeds)
        for j, i in enumerate(k_idx):
            out[i] = dict(ssim=r["ssim"][j * n:(j + 1) * n], bpp=r["bpp"][j * n:(j + 1) * n])
    res = dict(ssim=np.concatenate([o["ssim"] for o in out]), bpp=np.concatenate([o["bpp"] for o in out]))
    return res, picks


def one(job):
    name, images, jsz, ksz, seeds, l1, factor, regime = job
    t0 = time.time()
    Ds = float(l1["networks"][name]["s0"]["t95_ms"])
    Dl = 0.5 * Ds if regime == "budget, D/2" else Ds
    ctx = S.context_of(name)
    ratio, _, _ = s0_ratio(name, Ds, seeds)
    budgets = [image_budget(name, ratio, sz, img.shape[0] * img.shape[1]) / factor for (_, img), sz in zip(images, jsz)]
    mb = (lambda i: None) if regime == "bits free" else (lambda i: budgets[i])
    systems = {
        "JPEG": (lambda i, img: dict(S.choose_for_image(img, ctx, "deadline", deadline_ms=Dl, max_bpp=mb(i), sizes=jsz[i]), codec="jpeg")),
        "JPEG 2000": (lambda i, img: K.choose_for_image(img, ctx, "deadline", deadline_ms=Dl, max_bpp=mb(i), sizes=ksz[i])),
        "Auto (per image)": (lambda i, img: K.choose_codec(img, ctx, "deadline", deadline_ms=Dl, max_bpp=mb(i),
                                                           jpeg_sizes=jsz[i], j2k_sizes=ksz[i])),
    }
    k = len(seeds)
    res, share = {}, {}
    for s, ch in systems.items():
        res[s], picks = run_system(name, images, ch, seeds, Dl, lambda p: p.get("codec", "jpeg"))
        share[s] = float(np.mean([p.get("codec") == "j2k" for p in picks]))
    base = per_image(res["JPEG"]["ssim"], k)
    out = dict(network=name, role=N.network(name).get("role"), regime=regime, deadline_ms=Dl, systems={})
    for s, r in res.items():
        out["systems"][s] = dict(ssim=float(r["ssim"].mean()), shown=float((r["ssim"] > 0).mean()), bpp=float(r["bpp"].mean()),
                                 j2k_share=share[s], minus_jpeg=None if s == "JPEG" else X.paired(per_image(r["ssim"], k), base))
    out["budget_bpp_mean"] = float(np.mean(budgets))
    out["seconds"] = round(time.time() - t0, 1)
    print(f"[{regime:11s}] {name:9s} D {Dl:6.0f} | " + " | ".join(
        f"{s} {v['ssim']:.3f} ({100 * v['shown']:.0f}%, {v['bpp']:.2f} bpp, J2K {100 * v['j2k_share']:.0f}%)" for s, v in out["systems"].items()), flush=True)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache-only", action="store_true")
    a = ap.parse_args()
    if a.cache_only or not K.CACHE.exists():
        build_cache()
        if a.cache_only:
            return
    t0 = time.time()
    seeds = (1, 2, 3, 4)
    l1 = json.load(open(C.OUT / "level1" / "summary.json"))
    factor = float(json.load(open(C.OUT / "limits" / "limits.json"))["calibration"]["factor"])
    images = test_images(PER_SOURCE)
    jsz = [S.image_sizes(img) for _, img in images]
    ksz = [K.image_sizes(img) for _, img in images]
    jobs = [(n, images, jsz, ksz, seeds, l1, factor, g) for g in ("budget", "bits free", "budget, D/2") for n in N.networks()]
    with Pool(os.cpu_count()) as pool:
        results = pool.map(one, jobs, chunksize=1)
    rows = [dict(network=r["network"], role=r["role"], regime=r["regime"], deadline_ms=r["deadline_ms"], system=s,
                 **{kk: v for kk, v in x.items() if kk != "minus_jpeg"},
                 minus_jpeg=(x["minus_jpeg"] or {}).get("diff"),
                 lo=(x["minus_jpeg"] or {}).get("ci95", [None, None])[0], hi=(x["minus_jpeg"] or {}).get("ci95", [None, None])[1],
                 p=(x["minus_jpeg"] or {}).get("wilcoxon_p"))
            for r in results for s, x in r["systems"].items()]
    pd.DataFrame(rows).to_csv(OUT / "j2k_systems.csv", index=False)
    json.dump(dict(images=len(images), seeds=len(seeds), k=K.KG.tolist(), r=K.RG.tolist(), results=results,
                   seconds=round(time.time() - t0, 1)),
              open(OUT / "j2k.json", "w"), indent=1, default=lambda o: o.item() if hasattr(o, "item") else str(o))
    print("done", round(time.time() - t0), "s", flush=True)


if __name__ == "__main__":
    main()
