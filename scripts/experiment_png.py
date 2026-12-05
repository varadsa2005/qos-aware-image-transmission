"""PNG (lossless) or JPEG (lossy)?  And a switch that sends lossless when there is time.

Question: PNG keeps every pixel (SSIM = 1.0), but its file is several times bigger than a JPEG.  When does it
arrive in time, and is "lossless when there is time, JPEG otherwise" better than JPEG alone?

The same 60 held-out test images x 4 NS-3 seeds on all 10 networks, at S0's own deadline D (and at D/2), with
the link told so that only the codec choice differs.  The selective-repeat transport is used throughout.
Systems:
    JPEG (ours)          the content-aware JPEG choice, deadline mode (bits free): best expected SSIM whose
                         predicted t95 meets D
    PNG always           the image as PNG (compression 9), sent with the fastest transport setting the table has
    WebP-lossless always the same with lossless WebP (usually 20-30% smaller than PNG)
    Switch               per image: lossless (the smaller of PNG and WebP-lossless) when its predicted t95 meets
                         the guarded deadline and its expected SSIM (completion probability x 1.0) beats the JPEG
                         choice; otherwise the JPEG choice
Also reported: how often a lossless file fits the per-image bit budget of the budgeted policy (S0's own bits).

    NS3_DIR=... python scripts/experiment_png.py         # about 10 minutes on 2 cores
Writes outputs/png/png.json and png_systems.csv."""
import os
os.environ.setdefault("OMP_NUM_THREADS", "1")
import json  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from multiprocessing import Pool  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from smartqos_dl import config as C, level1 as L1, level2 as L2, netsim as N  # noqa: E402
from smartqos_dl import statx as X, systems as S  # noqa: E402
from experiment_e2e import PER_SOURCE, merge, per_image, test_images  # noqa: E402
from experiment_limits import image_budget, s0_ratio  # noqa: E402

OUT = C.OUT / "png"


def lossless_sizes(img):
    import cv2
    bgr = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
    png = len(cv2.imencode(".png", bgr, [cv2.IMWRITE_PNG_COMPRESSION, 9])[1])
    webp = len(cv2.imencode(".webp", bgr, [cv2.IMWRITE_WEBP_QUALITY, 101])[1])     # quality > 100 = lossless
    dec = cv2.imdecode(cv2.imencode(".webp", bgr, [cv2.IMWRITE_WEBP_QUALITY, 101])[1], cv2.IMREAD_COLOR)
    assert np.array_equal(dec, bgr), "WebP lossless is not lossless"
    return png, webp


def fastest_transport(table, nbytes, D):
    """Best (payload, window, retries) for one file of nbytes: highest completion probability among those meeting D,
    else the lowest t95."""
    st = table.stats(np.array([[float(nbytes)]]))
    p, t, w = (st[k][0, 0] for k in ("p_ok", "t95", "wire"))                  # (P, W, T)
    ok = t <= D if D is not None else np.ones(t.shape, bool)
    score = np.where(ok, p - 1e-9 * t, -np.inf) if ok.any() else -t
    i, j, k = np.unravel_index(int(np.argmax(score)), t.shape)
    return dict(payload=int(table.payloads[i]), window=int(table.windows[j]), retries=int(table.retries[k]),
                p_ok=float(p[i, j, k]), t95_ms=float(t[i, j, k]), wire=float(w[i, j, k]), meets=bool(ok.any()))


def send_lossless(name, items, seeds, D):
    """items: (nbytes, transport dict, pixels). SSIM 1.0 when complete by D, else 0."""
    rows = [(n, tr["payload"], tr["window"], tr["retries"], s) for n, tr, _ in items for s in seeds]
    df = N.sweep(N.network(name), rows, workers=1)
    ok = df["complete"].to_numpy().astype(bool) & (df["rx_complete_ms"].to_numpy() <= D)
    px = np.repeat([p for _, _, p in items], len(seeds))
    return dict(ssim=ok.astype(float), bpp=df["wire_bytes"].to_numpy() * 8.0 / px)


def one(job):
    name, images, sizes, lossless, seeds, l1, factor, scale = job
    t0 = time.time()
    Ds = float(l1["networks"][name]["s0"]["t95_ms"])
    D = scale * Ds
    ctx = S.context_of(name)
    net = S.nearest(ctx, list(L1.load_policy()))
    table = S._table(net)
    Dg = S.guarded_deadline(ctx, net, D)
    k = len(seeds)
    res, picks = {}, dict(lossless=0)
    jpeg, sw, png_items, webp_items, sw_lossless = [], [], [], [], []
    for (iid, img), sz, (png, webp) in zip(images, sizes, lossless):
        px = img.shape[0] * img.shape[1]
        p = S.choose_for_image(img, ctx, "deadline", deadline_ms=D, sizes=sz)
        e1 = L2.Evaluator(name, [(iid, img)], seeds=seeds)
        rj = e1.evaluate(L2.level1_as_level2(p), deadline_ms=D, strict=True)
        jpeg.append(rj)
        png_items.append((png, fastest_transport(table, png, Dg), px))
        webp_items.append((webp, fastest_transport(table, webp, Dg), px))
        small = min(png, webp)
        tr = fastest_transport(table, small, Dg)
        use = tr["meets"] and tr["p_ok"] * 1.0 > p["exp_ssim"]
        sw.append(("lossless", (small, tr, px)) if use else ("jpeg", rj))
        picks["lossless"] += int(use)
    res["JPEG (ours, bits free)"] = merge(jpeg)
    res["PNG always"] = send_lossless(name, png_items, seeds, D)
    res["WebP-lossless always"] = send_lossless(name, webp_items, seeds, D)
    ll = [it for kind, it in sw if kind == "lossless"]
    ll_res = send_lossless(name, ll, seeds, D) if ll else None
    ssim, bpp, n = [], [], 0
    for kind, it in sw:
        if kind == "jpeg":
            ssim.append(it["ssim"]), bpp.append(it["bpp"])
        else:
            ssim.append(ll_res["ssim"][n * k:(n + 1) * k]), bpp.append(ll_res["bpp"][n * k:(n + 1) * k])
            n += 1
    res["Switch: lossless when it fits, else JPEG"] = dict(ssim=np.concatenate(ssim), bpp=np.concatenate(bpp))
    # budget check: would a lossless file fit the budgeted policy's per-image budget (S0's bits)?
    fit = None
    if scale == 1.0:
        ratio, _, _ = s0_ratio(name, Ds, seeds)
        budgets = [image_budget(name, ratio, sz, img.shape[0] * img.shape[1]) / factor for (_, img), sz in zip(images, sizes)]
        need = [min(pn, wb) * 8.0 / (img.shape[0] * img.shape[1]) for (_, img), (pn, wb) in zip(images, lossless)]
        fit = float(np.mean([n_ <= b for n_, b in zip(need, budgets)]))
    base = per_image(res["JPEG (ours, bits free)"]["ssim"], k)
    out = dict(network=name, role=N.network(name).get("role"), deadline_ms=D, scale=scale,
               lossless_chosen=picks["lossless"], images=len(images), lossless_fits_s0_budget=fit, systems={})
    for s, r in res.items():
        out["systems"][s] = dict(ssim=float(r["ssim"].mean()), shown=float((r["ssim"] > 0).mean()),
                                 perfect=float((r["ssim"] >= 0.9999).mean()), bpp=float(np.mean(r["bpp"])),
                                 minus_jpeg=None if s.startswith("JPEG") else X.paired(per_image(r["ssim"], k), base))
    out["seconds"] = round(time.time() - t0, 1)
    print(f"[D x {scale}] {name:9s} D {D:6.0f} | lossless picked {picks['lossless']}/{len(images)} | " +
          " | ".join(f"{s.split(' ')[0]} {v['ssim']:.3f} ({100 * v['shown']:.0f}%, {v['bpp']:.1f} bpp)" for s, v in out["systems"].items()),
          flush=True)
    return out


def main():
    t0 = time.time()
    seeds = (1, 2, 3, 4)
    l1 = json.load(open(C.OUT / "level1" / "summary.json"))
    factor = float(json.load(open(C.OUT / "limits" / "limits.json"))["calibration"]["factor"])
    images = test_images(PER_SOURCE)
    sizes = [S.image_sizes(img) for _, img in images]
    lossless = [lossless_sizes(img) for _, img in images]
    px = np.array([img.shape[0] * img.shape[1] for _, img in images])
    bpp_png = np.array([a for a, _ in lossless]) * 8 / px
    bpp_webp = np.array([b for _, b in lossless]) * 8 / px
    bpp_jpeg = {q: np.array([sz[list(L1.QG).index(q), -1] for sz in sizes]) * 8 / px for q in (50, 75, 90, 95)}
    jobs = [(n, images, sizes, lossless, seeds, l1, factor, s) for s in (1.0, 0.5) for n in N.networks()]
    with Pool(os.cpu_count()) as pool:
        results = pool.map(one, jobs, chunksize=1)
    OUT.mkdir(parents=True, exist_ok=True)
    rows = [dict(network=r["network"], role=r["role"], scale=r["scale"], deadline_ms=r["deadline_ms"], system=s,
                 **{k: v for k, v in x.items() if k != "minus_jpeg"},
                 minus_jpeg=(x["minus_jpeg"] or {}).get("diff"),
                 lo=(x["minus_jpeg"] or {}).get("ci95", [None, None])[0], hi=(x["minus_jpeg"] or {}).get("ci95", [None, None])[1])
            for r in results for s, x in r["systems"].items()]
    pd.DataFrame(rows).to_csv(OUT / "png_systems.csv", index=False)
    summ = dict(images=len(images), seeds=len(seeds),
                file_bpp=dict(png=dict(mean=float(bpp_png.mean()), min=float(bpp_png.min()), max=float(bpp_png.max())),
                              webp_lossless=dict(mean=float(bpp_webp.mean()), min=float(bpp_webp.min()), max=float(bpp_webp.max())),
                              **{f"jpeg_q{q}_full": dict(mean=float(v.mean())) for q, v in bpp_jpeg.items()}),
                results=results, seconds=round(time.time() - t0, 1))
    json.dump(summ, open(OUT / "png.json", "w"), indent=1, default=lambda o: o.item() if hasattr(o, "item") else str(o))
    print("file bpp:", json.dumps(summ["file_bpp"]), flush=True)


if __name__ == "__main__":
    main()
