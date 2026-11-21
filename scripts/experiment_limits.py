"""Two limitations of the end-to-end experiment, addressed and measured (Section 7.8 of the report).

L1  The sender was TOLD the link (rate, delay, loss).  Here it MEASURES it: a short paced probe at the start of each
    session (32 packets of 500 bytes, 4 in flight), then a passive update after every image from the transfer
    itself (one-way delay, resend share, and a lower rate only after a missed deadline).  The probe's bytes are charged to the session's images.
L2  The policy spent 1-14% more wire bits than S0 actually spent, because its budget was S0's MEAN spend on the
    optimisation images while S0 itself spends less on small images and stops sending when it gives up.  Here the
    budget is PER IMAGE: S0's predicted spend on this very image (S0's file size for it times S0's measured
    wire-to-file ratio on the network), scaled by a safety factor for the transfer table's under-prediction.
    Both the ratio and the factor are calibrated on the optimisation images only; the test images are untouched.

Systems on the same 60 test images x 4 seeds as experiment_e2e.py, at S0's own deadline D:
    S0          the team's controller
    CA-told     content-aware policy, told context, old mean budget B  (as in experiment_e2e.py)
    CA-fair     content-aware policy, told context, per-image budget
    CA-probe    content-aware policy, MEASURED context, per-image budget, probe bytes charged

    NS3_DIR=... python scripts/experiment_limits.py            # about 30 minutes on 2 cores
Writes outputs/limits/limits.json and limits_systems.csv."""
import os
os.environ.setdefault("OMP_NUM_THREADS", "1")
import argparse  # noqa: E402
import json  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from multiprocessing import Pool  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from smartqos_dl import config as C, datasets as D, level1 as L1, level2 as L2, netsim as N  # noqa: E402
from smartqos_dl import statx as X, systems as S  # noqa: E402
from experiment_e2e import PER_SOURCE, merge, per_image, test_images  # noqa: E402

PROBE = dict(packets=32, payload=500, window=4)
PRIOR_LOSS, PRIOR_WEIGHT = 0.02, 32.0          # loss estimate shrunk toward 2% with the weight of 32 packets
ALPHA = 0.3                                    # passive update weight per image


# ------------------------------------------------------------------------------------------ link measurement
def probe(net, run):
    """Paced packet train: bottleneck rate from the arrival spacing, one-way delay from the fastest packet, loss
    from the missing packets (shrunk toward a prior, since 32 packets resolve loss only to about 3%)."""
    t = N.transfer(None, net, n_bytes=PROBE["packets"] * PROBE["payload"], payload=PROBE["payload"],
                   window=PROBE["window"], retries=0, run=run)
    a = t.arrival_ms
    idx = np.where(a >= 0)[0]
    wire = PROBE["payload"] + N.DATA_HDR + N.LOWER
    rate = 0.5
    if len(idx) >= 3:                          # back-to-back packets leave the bottleneck one serialisation apart
        gaps = np.diff(a[idx]) / np.diff(idx)
        gaps = gaps[gaps > 0]
        if len(gaps):
            rate = wire * 8 / (np.percentile(gaps, 25) / 1000.0) / 1e6
    delay = float(min(a[i] - t.tx_ms[i][0] for i in idx)) if len(idx) else 100.0
    lost = PROBE["packets"] - len(idx)
    loss = (lost + PRIOR_LOSS * PRIOR_WEIGHT) / (PROBE["packets"] + PRIOR_WEIGHT)
    return dict(rate_mbps=float(rate), delay_ms=delay, loss=float(loss)), int(t.wire_bytes), float(t.sender_ms)


def observe(ctx, t, n_bytes, probe_rate, on_time):
    """Passive update from one finished image transfer.  Delay: the fastest one-way time seen.  Loss: the share of
    transmissions that were resends, smoothed.  Rate: a small file's goodput is limited by its window and size, so it
    is only a LOWER bound on the link rate and is never used to lower the estimate; only a transfer that missed the
    deadline lowers it (x 0.8, floored at 0.4 x the probe's rate), and on-time transfers let it recover toward the
    probe's rate.  (A first version that averaged in the goodput collapsed the estimate; it is kept in
    outputs/limits/limits_v1_passive_goodput.json.)"""
    a = t.arrival_ms
    idx = np.where(a >= 0)[0]
    one_way = float(min(a[i] - t.tx_ms[i][0] for i in idx)) if len(idx) else ctx["delay_ms"]
    resend = max(0.0, (t.transmissions - t.total) / max(1, t.transmissions))
    mix = lambda old, new: (1 - ALPHA) * old + ALPHA * new  # noqa: E731
    rate = ctx["rate_mbps"]
    rate = max(0.4 * probe_rate, 0.8 * rate) if not on_time else min(probe_rate, rate * 1.1)
    return dict(rate_mbps=float(rate), delay_ms=float(min(ctx["delay_ms"], one_way)), loss=float(mix(ctx["loss"], resend)))


# ------------------------------------------------------------------------------------------ per-image budget
def s0_ab(name):
    s = S.s0_setting(S.context_of(name))
    return int(np.where(L1.QG == s["q"])[0][0]), int(np.argmin(np.abs(L1.RG - s["r"]))), s


def s0_ratio(name, deadline_ms, seeds):
    """S0's wire bytes (counted to its deadline, as in the experiment) per file byte, on the optimisation images."""
    rows = D.images("optimisation", "sandbox")
    imgs = [(rows.loc[j, "id"], D.load(rows.loc[j])) for j in range(len(rows))]
    ev = L2.Evaluator(name, imgs, seeds=seeds)
    _, _, s = s0_ab(name)
    r = ev.evaluate_legacy(s["q"], s["r"], s["receiver"], s["payload"], s["retries"], s["timeout_ms"], deadline_ms=deadline_ms)
    files = np.repeat([len(ev._encoded(i, s["q"], s["r"], "base").data) for i in range(len(imgs))], len(seeds))
    px = np.repeat([im.shape[0] * im.shape[1] for _, im in imgs], len(seeds))
    wire = r["bpp"] * px / 8.0
    return float(wire.sum() / files.sum()), imgs, ev


def image_budget(name, ratio, sz, px):
    a, b, _ = s0_ab(name)
    return ratio * float(sz[a, b]) * 8.0 / px


def calibrate(name, Dl, seeds):
    """On the optimisation images: S0's wire/file ratio, then how much the transfer table under-predicts the
    wire bits of the content-aware picks made with that budget (measured / predicted)."""
    ratio, imgs, _ = s0_ratio(name, Dl, seeds)
    ctx = S.context_of(name)
    meas, pred = [], []
    for iid, img in imgs:
        px = img.shape[0] * img.shape[1]
        sz = S.image_sizes(img)
        p = S.choose_for_image(img, ctx, "deadline", deadline_ms=Dl, max_bpp=image_budget(name, ratio, sz, px), sizes=sz)
        r = L2.Evaluator(name, [(iid, img)], seeds=seeds).evaluate(L2.level1_as_level2(p), deadline_ms=Dl, strict=True)
        meas.append(float(r["bpp"].mean()))
        pred.append(p["wire_bpp"])
    return dict(network=name, s0_wire_per_file_byte=ratio, table_underprediction=float(np.sum(meas) / np.sum(pred)))


# ------------------------------------------------------------------------------------------ one network
def one_network(job):
    name, images, sizes, seeds, l1, cal = job
    t0 = time.time()
    s0_opt = l1["networks"][name]["s0"]
    Dl, B = float(s0_opt["t95_ms"]), float(s0_opt["wire_bpp"])
    ctx_told = S.context_of(name)
    ratio, _, _ = s0_ratio(name, Dl, seeds)
    safety = 1.0 / cal["factor"]
    ev = L2.Evaluator(name, images, seeds=seeds)
    s = S.s0_setting(ctx_told)
    res = {"S0": ev.evaluate_legacy(s["q"], s["r"], s["receiver"], s["payload"], s["retries"], s["timeout_ms"], deadline_ms=Dl)}
    told, fair = [], []
    budgets = []
    for (iid, img), sz in zip(images, sizes):
        px = img.shape[0] * img.shape[1]
        bi = image_budget(name, ratio, sz, px)
        budgets.append(bi)
        e1 = L2.Evaluator(name, [(iid, img)], seeds=seeds, costs=ev.costs)
        p = S.choose_for_image(img, ctx_told, "deadline", deadline_ms=Dl, max_bpp=B, sizes=sz)
        told.append(e1.evaluate(L2.level1_as_level2(p), deadline_ms=Dl, strict=True))
        p = S.choose_for_image(img, ctx_told, "deadline", deadline_ms=Dl, max_bpp=bi * safety, sizes=sz)
        fair.append(e1.evaluate(L2.level1_as_level2(p), deadline_ms=Dl, strict=True))
    res["CA-told"], res["CA-fair"] = merge(told), merge(fair)
    # measured context: sessions, one per seed, images in a fixed order; the probe is charged to its session
    per_img = {i: [] for i in range(len(images))}
    probes, matches, contexts = [], [], []
    for seed in seeds:
        ctx, pbytes, pms = probe(name, run=1000 + seed)
        probes.append(dict(rate_mbps=ctx["rate_mbps"], delay_ms=ctx["delay_ms"], loss=ctx["loss"], bytes=pbytes, ms=pms))
        share = pbytes / len(images)
        for i, ((iid, img), sz) in enumerate(zip(images, sizes)):
            px = img.shape[0] * img.shape[1]
            charge = share * 8.0 / px
            bi = max(0.0, budgets[i] - charge) * safety
            p = S.choose_for_image(img, ctx, "deadline", deadline_ms=Dl, max_bpp=bi, sizes=sz)
            matches.append(p["network"])
            e1 = L2.Evaluator(name, [(iid, img)], seeds=(seed,), costs=ev.costs)
            st = L2.level1_as_level2(p)
            r = e1.evaluate(st, deadline_ms=Dl, strict=True)
            r = dict(r, bpp=r["bpp"] + charge)
            per_img[i].append(r)
            key = (0, st["q"], st["r"], "base", st["payload"], "seq", st["window"], st["retries"], seed)
            t = e1._sim[key]
            ctx = observe(ctx, t, len(e1._packets(0, st["q"], st["r"], "base", st["payload"], "seq").stream),
                          probes[-1]["rate_mbps"], bool(r["ssim"][0] > 0))
            contexts.append(ctx)
    parts = []
    for i in range(len(images)):
        rs = per_img[i]
        parts.append(dict(ssim=np.concatenate([r["ssim"] for r in rs]), psnr=np.concatenate([r["psnr"] for r in rs]),
                          end_ms=np.concatenate([r["end_ms"] for r in rs]), bpp=np.concatenate([r["bpp"] for r in rs]),
                          cpu_ms=np.concatenate([r["cpu_ms"] for r in rs]),
                          decodable=float(np.mean([r["decodable"] for r in rs])), complete=float(np.mean([r["complete"] for r in rs]))))
    res["CA-probe"] = merge(parts)
    n_seeds = len(seeds)
    s0_img = per_image(res["S0"]["bpp"], n_seeds)
    out = dict(network=name, role=N.network(name).get("role"), deadline_ms=Dl, mean_budget_bpp=B,
               s0_wire_per_file_byte=ratio, told_match=S.nearest(ctx_told, list(L1.load_policy())),
               probe=probes, measured_match_share={m: matches.count(m) / len(matches) for m in set(matches)},
               final_context=contexts[-1], systems={}, seconds=0.0)
    base = per_image(res["S0"]["ssim"], n_seeds)
    for k, r in res.items():
        b_img = per_image(r["bpp"], n_seeds)
        out["systems"][k] = dict(ssim=float(r["ssim"].mean()), shown=float((r["ssim"] > 0).mean()),
                                 wire_bpp=float(r["bpp"].mean()), t95_ms=float(np.percentile(r["end_ms"], 95)),
                                 bits_vs_s0=float(r["bpp"].mean() / res["S0"]["bpp"].mean()),
                                 images_within_s0_bits=float((b_img <= s0_img * 1.0001).mean()),
                                 minus_s0=X.paired(per_image(r["ssim"], n_seeds), base) if k != "S0" else None)
    out["probe_vs_told"] = X.paired(per_image(res["CA-probe"]["ssim"], n_seeds), per_image(res["CA-fair"]["ssim"], n_seeds))
    out["seconds"] = round(time.time() - t0, 1)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=4)
    ap.add_argument("--workers", type=int, default=os.cpu_count())
    a = ap.parse_args()
    seeds = tuple(range(1, a.seeds + 1))
    l1 = json.load(open(C.OUT / "level1" / "summary.json"))
    out = C.OUT / "limits"
    out.mkdir(parents=True, exist_ok=True)
    names = list(N.networks())
    opt = [n for n in names if N.network(n).get("role") == "optimise"]
    t0 = time.time()
    with Pool(a.workers) as pool:
        cals = pool.map(lambda_cal, [(n, float(l1["networks"][n]["s0"]["t95_ms"]), seeds) for n in opt], chunksize=1)
    factor = max(c["table_underprediction"] for c in cals)
    cal = dict(per_network=cals, factor=factor, seconds=round(time.time() - t0, 1))
    print("calibration:", json.dumps(cal), flush=True)
    images = test_images(PER_SOURCE)
    sizes = [S.image_sizes(img) for _, img in images]
    with Pool(a.workers) as pool:
        results = pool.map(one_network, [(n, images, sizes, seeds, l1, cal) for n in names], chunksize=1)
    rows = []
    for r in results:
        for k, v in r["systems"].items():
            rows.append(dict(network=r["network"], role=r["role"], system=k, **{kk: vv for kk, vv in v.items() if kk != "minus_s0"},
                             minus_s0=(v["minus_s0"] or {}).get("diff")))
        print(f"{r['network']:10s} told->{r['told_match']:9s} measured->{r['measured_match_share']} | " + " | ".join(
            f"{k} {v['ssim']:.3f} ({100 * v['shown']:.0f}% shown, {v['bits_vs_s0']:.3f}x S0 bits, "
            f"{100 * v['images_within_s0_bits']:.0f}% imgs <= S0)" for k, v in r["systems"].items()), flush=True)
    pd.DataFrame(rows).to_csv(out / "limits_systems.csv", index=False)
    summ = dict(calibration=cal, probe=PROBE, prior=dict(loss=PRIOR_LOSS, weight=PRIOR_WEIGHT), alpha=ALPHA,
                test_images=len(images), seeds=a.seeds, seconds=round(time.time() - t0, 1),
                networks={r["network"]: r for r in results})
    for k in ("CA-told", "CA-fair", "CA-probe"):
        summ[k] = dict(bits_vs_s0=[r["systems"][k]["bits_vs_s0"] for r in results],
                       better_than_s0_everywhere=all(r["systems"][k]["minus_s0"]["ci95"][0] > 0 for r in results),
                       ssim_minus_s0=[r["systems"][k]["minus_s0"]["diff"] for r in results],
                       shown=[r["systems"][k]["shown"] for r in results])
    summ["probe_minus_told"] = {r["network"]: r["probe_vs_told"]["diff"] for r in results}
    json.dump(summ, open(out / "limits.json", "w"), indent=1, default=lambda o: o.item() if hasattr(o, "item") else str(o))
    print("done", round(time.time() - t0), "s", flush=True)


def lambda_cal(job):
    return calibrate(*job)


if __name__ == "__main__":
    main()
