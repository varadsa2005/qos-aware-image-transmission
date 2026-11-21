"""End-to-end experiment on held-out test images and all eight networks (hypotheses H4 and H7).

Every image is sent through NS-3 and scored after decoding and repair, against its original.  For each network
the requirement is what the team's controller (S0) itself achieves on the optimisation images: its 95th-percentile
time D and its wire bits per pixel B.  An image that is not decodable by D counts as SSIM 0.
    S0            the team's controller: thresholds, stop-and-wait, complete-or-fail
    S2-L1         the policy: the stored front point with the best expected SSIM within D and B, complete-or-fail
    S2-L2         S2-L1's setting sent as a progressive JPEG; the receiver decodes what has arrived at D
    S2-CA         content-aware policy: each image gets its own setting from the transfer table at its own file
                  sizes, within D and B, complete-or-fail
    S2-CA-time    the same within D only (bits free): what the time budget alone buys
    fixed         the best single non-adaptive setting: highest mean expected SSIM among the settings that meet the
                  requirement (D, B) of all five optimisation networks (systems.best_fixed), complete-or-fail
    oracle        unseen networks only: the pick from the network's own exact front, complete-or-fail
The sender knows only the nominal context of the link (rate, delay, loss); on the three unseen networks the policy
uses the nearest stored front.  Paired statistics use one value per image (the mean over its NS-3 seeds).
Second part: the policy's balanced points on all test images, delivered complete, against the expected SSIM
predicted on the optimisation images (H7).

    python scripts/experiment_e2e.py                          # about 20 minutes on 2 cores
    python scripts/experiment_e2e.py --skip-generalisation    # first part only; keeps an earlier H7 result
Writes outputs/e2e/e2e.json, e2e_systems.csv, e2e_samples.json and generalisation.csv."""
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
from smartqos_dl import config as C, datasets as D, level1 as L1, level2 as L2, netsim as N  # noqa: E402
from smartqos_dl import statx as X, systems as S  # noqa: E402

PER_SOURCE = {"kodak": 14, "coco128": 12, "urban100": 12, "bsds500_test": 12, "bsds500_train": 5, "bsds500_val": 5}


def test_images(per_source, seed=C.MASTER_SEED):
    rng = np.random.default_rng(seed + 77)
    out = []
    for source, n in per_source.items():
        rows = D.images("test", "sandbox", source=source)
        pick = rng.choice(len(rows), size=min(n, len(rows)), replace=False)
        out += [(rows.loc[j, "id"], D.load(rows.loc[j])) for j in sorted(pick)]
    return out


def describe(r):
    shown = r["ssim"] > 0
    return dict(ssim=float(r["ssim"].mean()), psnr_shown=float(r["psnr"][shown].mean()) if shown.any() else 0.0,
                ssim_shown=float(r["ssim"][shown].mean()) if shown.any() else 0.0,
                shown=float(shown.mean()), decodable=float(r["decodable"]), complete=float(r["complete"]),
                t50_ms=float(np.median(r["end_ms"])), t95_ms=float(np.percentile(r["end_ms"], 95)),
                cpu_ms=float(r["cpu_ms"].mean()), wire_bpp=float(r["bpp"].mean()),
                bits_per_shown_image_bpp=float(r["bpp"].sum() / max(1, shown.sum())))


def per_image(x, n_seeds):
    """Sample-level values (image-major) -> one value per image."""
    return np.asarray(x, float).reshape(-1, n_seeds).mean(1)


def merge(parts):
    """Per-image results (each over the same seeds) -> one result in the evaluator's image-major sample order."""
    cat = lambda k: np.concatenate([r[k] for r in parts])  # noqa: E731
    return dict(ssim=cat("ssim"), psnr=cat("psnr"), end_ms=cat("end_ms"), bpp=cat("bpp"), cpu_ms=cat("cpu_ms"),
                decodable=float(np.mean([r["decodable"] for r in parts])), complete=float(np.mean([r["complete"] for r in parts])))


def content_aware(name, images, sizes, seeds, ctx, Dl, B, costs, guard=True):
    res, picks = [], []
    for (iid, img), sz in zip(images, sizes):
        p = S.choose_for_image(img, ctx, "deadline", deadline_ms=Dl, max_bpp=B, sizes=sz, guard=guard)
        ev1 = L2.Evaluator(name, [(iid, img)], seeds=seeds, costs=costs)
        res.append(ev1.evaluate(L2.level1_as_level2(p), deadline_ms=Dl, strict=True))
        picks.append(p)
    return merge(res), picks


def one_network(args):
    name, images, sizes, seeds, l1, fixed = args
    ctx = S.context_of(name)
    s0_opt = l1["networks"][name]["s0"]
    Dl, B = float(s0_opt["t95_ms"]), float(s0_opt["wire_bpp"])
    pol = S.Policy()
    ev = L2.Evaluator(name, images, seeds=seeds)
    t0 = time.time()
    res = {}
    s0 = S.s0_setting(ctx)
    res["S0"] = (ev.evaluate_legacy(s0["q"], s0["r"], s0["receiver"], s0["payload"], s0["retries"], s0["timeout_ms"],
                                    deadline_ms=Dl), s0)
    pick = pol.choose(ctx, "deadline", deadline_ms=Dl, max_bpp=B)
    set1 = L2.level1_as_level2(pick)
    res["S2-L1"] = (ev.evaluate(set1, deadline_ms=Dl, strict=True), pick)
    res["S2-L2"] = (ev.evaluate(dict(set1, layout="prog"), deadline_ms=Dl), dict(pick, layout="prog"))
    r_ca, picks = content_aware(name, images, sizes, seeds, ctx, Dl, B, ev.costs)
    res["S2-CA"] = (r_ca, dict(q=float(np.mean([p["q"] for p in picks])), r=float(np.mean([p["r"] for p in picks])),
                              receiver="per image", payload=int(np.median([p["payload"] for p in picks])),
                              window=int(np.median([p["window"] for p in picks])), retries=int(np.median([p["retries"] for p in picks]))))
    r_cat, picks_t = content_aware(name, images, sizes, seeds, ctx, Dl, None, ev.costs)
    res["S2-CA-time"] = (r_cat, dict(q=float(np.mean([p["q"] for p in picks_t])), r=float(np.mean([p["r"] for p in picks_t])),
                                     receiver="per image", payload=int(np.median([p["payload"] for p in picks_t])),
                                     window=int(np.median([p["window"] for p in picks_t])),
                                     retries=int(np.median([p["retries"] for p in picks_t]))))
    res["fixed"] = (ev.evaluate(L2.level1_as_level2(fixed), deadline_ms=Dl, strict=True), fixed)
    fronts = json.load(open(C.OUT / "level1" / "fronts.json"))
    if N.network(name).get("role") != "optimise":
        # the same deadline-only choice without the slow-link guard, to measure what the guard does
        r_ng, picks_ng = content_aware(name, images, sizes, seeds, ctx, Dl, None, ev.costs, guard=False)
        res["S2-CA-time-noguard"] = (r_ng, dict(q=float(np.mean([p["q"] for p in picks_ng])),
                                                r=float(np.mean([p["r"] for p in picks_ng])), receiver="per image",
                                                payload=int(np.median([p["payload"] for p in picks_ng])),
                                                window=int(np.median([p["window"] for p in picks_ng])),
                                                retries=int(np.median([p["retries"] for p in picks_ng]))))
        orc = L1.pick(fronts[name], "deadline", deadline_ms=Dl, max_bpp=B) or max(fronts[name], key=lambda p: p["exp_ssim"])
        res["oracle"] = (ev.evaluate(L2.level1_as_level2(orc), deadline_ms=Dl, strict=True), orc)
    out = dict(network=name, role=N.network(name).get("role"), matched_front=pick["network"], requirement_met_on_paper=pick["met"],
               deadline_ms=Dl, bit_budget_bpp=B, seconds=0.0, systems={}, samples={})
    for k, (r, setting) in res.items():
        out["systems"][k] = dict(describe(r), setting={kk: (vv.item() if hasattr(vv, "item") else vv) for kk, vv in setting.items()
                                                       if kk in ("q", "r", "receiver", "payload", "window", "retries", "layout")})
        out["samples"][k] = r["ssim"].tolist()
    base = per_image(res["S0"][0]["ssim"], len(seeds))
    out["paired_vs_S0"] = {k: X.paired(per_image(res[k][0]["ssim"], len(seeds)), base) for k in res if k != "S0"}
    if "oracle" in res:
        o = per_image(res["oracle"][0]["ssim"], len(seeds))
        out["regret"] = {k: float(o.mean() - res[k][0]["ssim"].mean()) for k in res if k != "oracle"}
        out["regret_ci95"] = {k: X.bootstrap_ci(o - per_image(res[k][0]["ssim"], len(seeds))) for k in res if k != "oracle"}
    out["seconds"] = round(time.time() - t0, 1)
    out["ns3_transfers"] = ev.transfers + len(images) * len(seeds) * 2
    out["content_aware_picks"] = [{k: p[k] for k in ("q", "r", "receiver", "payload", "window", "retries", "exp_ssim", "t95_ms", "file_bytes")}
                                  for p in picks]
    return out


def gen_one(job):
    """H7: one test image at every balanced policy point, delivered complete."""
    import cv2
    cv2.setNumThreads(1)
    from smartqos_dl import pipeline as P
    from smartqos_dl.enhance import enhance
    row, points = job
    img = D.load(row)
    H, W = img.shape[:2]
    out = []
    for net, p in points.items():
        _, dec = P.transmit(img, p["q"], p["r"])
        res = enhance(dec, q=p["q"], r=p["r"], out_size=(W, H), bgr=False, method=p["receiver"])
        out.append(dict(id=row["id"], source=row["source"], network=net, ssim=P.ssim_rgb(img, res), psnr=P.psnr(img, res)))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=4)
    ap.add_argument("--workers", type=int, default=os.cpu_count())
    ap.add_argument("--skip-generalisation", action="store_true")
    a = ap.parse_args()
    l1 = json.load(open(C.OUT / "level1" / "summary.json"))
    images = test_images(PER_SOURCE)
    pol = S.Policy()
    req = {n: (l1["networks"][n]["s0"]["t95_ms"], l1["networks"][n]["s0"]["wire_bpp"]) for n in pol.fronts}
    fixed = S.best_fixed(req)
    print(f"best fixed setting for all of {list(req)}: {fixed}", flush=True)
    names = list(N.networks())
    t0 = time.time()
    sizes = [S.image_sizes(img) for _, img in images]
    with Pool(a.workers) as pool:
        results = pool.map(one_network, [(n, images, sizes, tuple(range(1, a.seeds + 1)), l1, fixed) for n in names], chunksize=1)
    out = C.OUT / "e2e"
    out.mkdir(parents=True, exist_ok=True)
    res_samples = {r["network"]: r["samples"] for r in results}
    rows = []
    for r in results:
        for sysname, v in r["systems"].items():
            rows.append(dict(network=r["network"], system=sysname, **{k: v[k] for k in v if k != "setting"}, **v["setting"]))
        print(f"{r['network']:10s} D {r['deadline_ms']:6.0f} ms, B {r['bit_budget_bpp']:.3f} bpp | " + " | ".join(
            f"{k} {v['ssim']:.3f} ({100 * v['shown']:.0f}% shown by D, {v['wire_bpp']:.3f} bpp)" for k, v in r["systems"].items()),
            flush=True)
        for k, v in r["paired_vs_S0"].items():
            print(f"     {k} - S0: {v['diff']:+.4f} SSIM [{v['ci95'][0]:+.4f}, {v['ci95'][1]:+.4f}], p {v['wilcoxon_p']:.1e}, "
                  f"worse on {100 * v['worse_share']:.0f}% of images", flush=True)
        if "regret" in r:
            print("     regret vs oracle:", {k: round(v, 4) for k, v in r["regret"].items()}, flush=True)
    pd.DataFrame(rows).to_csv(out / "e2e_systems.csv", index=False)
    # H4 (research plan): on the optimisation networks the policy dominates S0 at S0's deadline and bits -- higher
    # mean SSIM (per-image interval above 0), 95th-percentile time within D, and no more wire bits than S0 spent;
    # on the unseen networks its regret against the oracle is below the best fixed setting's.
    orig = [r for r in results if r["role"] == "optimise"]
    unseen = [r for r in results if r["role"] != "optimise"]

    def dom(r, k):
        p, s, s0 = r["paired_vs_S0"][k], r["systems"][k], r["systems"]["S0"]
        return dict(network=r["network"], minus_s0=p["diff"], ci95=p["ci95"], wilcoxon_p=p["wilcoxon_p"],
                    t95_ms=s["t95_ms"], deadline_ms=r["deadline_ms"], bpp=s["wire_bpp"], s0_bpp=s0["wire_bpp"],
                    budget_bpp=r["bit_budget_bpp"], better=p["ci95"][0] > 0, in_time=s["t95_ms"] <= r["deadline_ms"],
                    within_budget=s["wire_bpp"] <= r["bit_budget_bpp"], no_more_bits_than_s0=s["wire_bpp"] <= s0["wire_bpp"])
    h4 = dict(original=[dom(r, "S2-L1") for r in orig], content_aware=[dom(r, "S2-CA") for r in results],
              unseen=[dict(network=r["network"], regret=r["regret"], regret_ci95=r["regret_ci95"],
                           bpp={k: r["systems"][k]["wire_bpp"] for k in r["systems"]}, budget_bpp=r["bit_budget_bpp"])
                      for r in unseen])
    for key in ("original", "content_aware"):
        for x in h4[key]:
            x["dominates"] = bool(x["better"] and x["in_time"] and x["no_more_bits_than_s0"])
    h4["holds_original"] = all(x["dominates"] for x in h4["original"])
    h4["better_at_deadline_within_budget"] = all(x["better"] and x["in_time"] and x["within_budget"] for x in h4["original"])
    mean_regret = {k: float(np.mean([x["regret"][k] for x in h4["unseen"]])) for k in ("S0", "S2-L1", "S2-CA", "fixed")}
    h4["mean_regret_unseen"] = mean_regret
    h4["holds_unseen"] = mean_regret["S2-L1"] < mean_regret["fixed"]                 # averaged over the unseen networks
    h4["unseen_networks_policy_lower"] = int(sum(x["regret"]["S2-L1"] < x["regret"]["fixed"] for x in h4["unseen"]))
    h4["holds_content_aware"] = all(x["better"] for x in h4["content_aware"])
    # slow-link guard on the held-out networks: deadline-only content-aware choice with and without it
    h4["guard"] = [dict(network=r["network"], **{k: dict(ssim=r["systems"][k]["ssim"], shown=r["systems"][k]["shown"],
                                                         wire_bpp=r["systems"][k]["wire_bpp"])
                                                for k in ("S2-CA-time", "S2-CA-time-noguard")},
                        guarded_minus_unguarded=X.paired(per_image(res_samples[r["network"]]["S2-CA-time"], a.seeds),
                                                         per_image(res_samples[r["network"]]["S2-CA-time-noguard"], a.seeds)))
                   for r in unseen]
    summary = dict(test_images=len(images), image_ids=[i for i, _ in images], seeds=a.seeds, seconds=round(time.time() - t0, 1),
                   ns3_transfers=int(sum(r["ns3_transfers"] for r in results)), fixed_setting=fixed, h4=h4,
                   networks={r["network"]: {k: v for k, v in r.items() if k != "samples"} for r in results})
    old = out / "e2e.json"
    if a.skip_generalisation and old.exists() and "h7" in json.load(open(old)):
        summary["h7"] = json.load(open(old))["h7"]                     # unchanged by this part
    json.dump(summary, open(out / "e2e.json", "w"), indent=1, default=lambda o: o.item() if hasattr(o, "item") else str(o))
    json.dump({r["network"]: r["samples"] for r in results}, open(out / "e2e_samples.json", "w"))
    print("H4:", json.dumps({k: h4[k] for k in ("holds_original", "better_at_deadline_within_budget", "holds_unseen",
                                                "holds_content_aware")}), flush=True)
    if a.skip_generalisation:
        return
    # ---------------------------------------------------------------- H7: generalisation to all test images
    points = {n: L1.pick(pol.fronts[n], "balanced") for n in pol.fronts}
    rows_t = [r for _, r in D.images("test", "sandbox").iterrows()]
    t1, recs = time.time(), []
    with Pool(a.workers) as pool:
        for part in pool.imap(gen_one, [(r, points) for r in rows_t], chunksize=4):
            recs += part
    g = pd.DataFrame(recs)
    g.to_csv(out / "generalisation.csv", index=False)
    cache = L1.ImageCache.load("sandbox")
    gen = {}
    for n, p in points.items():
        a_, b_ = int(np.where(L1.QG == p["q"])[0][0]), int(np.argmin(np.abs(L1.RG - p["r"])))
        opt = float(cache.ssim[:, a_, b_, L1.ENH.index(p["receiver"])].mean())
        d = g[g.network == n]
        lo, hi = X.bootstrap_ci(d.ssim)
        gen[n] = dict(setting={k: p[k] for k in ("q", "r", "receiver")}, ssim_optimisation=opt, ssim_test=float(d.ssim.mean()),
                      ci95=[lo, hi], gap=float(d.ssim.mean() - opt), psnr_test=float(d.psnr.mean()),
                      by_source={s: float(v) for s, v in d.groupby("source").ssim.mean().items()})
    h7 = dict(networks=gen, max_abs_gap=float(max(abs(v["gap"]) for v in gen.values())),
              holds=bool(max(abs(v["gap"]) for v in gen.values()) <= 0.01), test_images=len(rows_t),
              seconds=round(time.time() - t1, 1))
    summary["h7"] = h7
    json.dump(summary, open(out / "e2e.json", "w"), indent=1, default=lambda o: o.item() if hasattr(o, "item") else str(o))
    for n, v in gen.items():
        print(f"H7 {n:10s} q{v['setting']['q']} r{v['setting']['r']} {v['setting']['receiver']:9s}: optimisation SSIM "
              f"{v['ssim_optimisation']:.4f}, test {v['ssim_test']:.4f} (gap {v['gap']:+.4f})", flush=True)


if __name__ == "__main__":
    main()
