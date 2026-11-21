"""Optimise resize ratio r, JPEG quality q and the enhancer e together (deck slides 14-21, image
side; the network objectives come from the CN teammate's simulator).

On the exact-cache surrogate (mean over the 10 optimisation images):
  * exhaustive search of all 23,478 settings -> true reference fronts
  * NSGA-II, 10 repeats (seeds 1000-1009), population 80 x 60 generations
  * budget-matched weighted-sum PSO, 10 repeats (seeds 2000-2009), 5 deck weight vectors
  * coarse (36) and dense (540) grids, fixed baselines B1-B4
  * decision sheet (SSIM limits), then an EXACT check of every chosen setting on the
    14 held-out images (never used for training or tuning)."""
import json
import sys
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.stats import mannwhitneyu, shapiro, t as tdist, ttest_rel, wilcoxon  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from smartqos_dl import config as C, optimize as O, pipeline as P  # noqa: E402
from smartqos_dl.enhance import Enhancer  # noqa: E402

REF3, REF2 = np.full(3, 1.1), np.full(2, 1.1)
BASELINES = {"B1 High quality": (90, 1.0), "B2 Low bandwidth": (30, 0.5), "B3 Balanced": (60, 0.75),
             "B4 Naive UDP": (75, 1.0)}
TARGETS = [0.70, 0.75, 0.80, 0.85, 0.90, 0.95]
COL = {"none": "#8a8f98", "classical": "#c9772f", "hybrid": "#2f6bd6"}


def ci95(x):
    x = np.asarray(x, float)
    m = x.mean()
    h = tdist.ppf(0.975, len(x) - 1) * x.std(ddof=1) / np.sqrt(len(x))
    return float(m), float(m - h), float(m + h)


def main():
    out = C.OUT / "opt"
    sur = O.Surrogate(out / "cache_opt.npz")
    fobj = lambda X: O.evaluate(sur, X)[0]  # noqa: E731

    # 1. exhaustive reference: every setting the optimiser could pick
    FX, MX = O.exhaustive(sur)
    R3 = FX[O.nondominated(FX)]
    hv_true = O.hv3d(R3, REF3)
    fr = {}
    for k, m in enumerate(O.ENH):
        sel = np.where(MX["e"] == k)[0]
        fr[m] = sel[O.front_2d(MX["bpp"][sel], MX["ssim"][sel])]
    shift = {m: {f"{s:.2f}": (lambda b0, b1: None if b0 is None or b1 is None else 1 - b1 / b0)(
        O.bpp_at(MX["bpp"][fr["none"]], MX["ssim"][fr["none"]], s), O.bpp_at(MX["bpp"][fr[m]], MX["ssim"][fr[m]], s))
        for s in TARGETS} for m in ("classical", "hybrid")}
    hv2 = {m: O.hv2d(FX[fr[m]][:, :2], REF2) for m in O.ENH}
    print("reference front points", len(R3), "HV", round(hv_true, 5), "2-D HV", {k: round(v, 5) for k, v in hv2.items()})

    # 2. NSGA-II
    nsga = []
    for seed in range(1000, 1010):
        Xf, Ff, log = O.nsga2(fobj, O.LB, O.UB, pop=80, gens=60, seed=seed, hv_fn=lambda F: O.hv3d(F, REF3))
        nsga.append(dict(seed=seed, hv=O.hv3d(Ff, REF3), igd=O.igd(Ff, R3), log=log, X=Xf))
    print("NSGA-II HV", np.round([d["hv"] for d in nsga], 5))

    # 3. budget-matched PSO (5 deck weight vectors x 960 evaluations)
    W = [O.image_side_weights(w) for w in O.DECK_WEIGHTS.values()]
    pso = []
    for seed in range(2000, 2010):
        G = np.array([O.pso_weighted(fobj, O.LB, O.UB, w, seed=seed * 10 + k) for k, w in enumerate(W)])
        Fg = fobj(G)
        keep = O.nondominated(Fg)
        pso.append(dict(seed=seed, hv=O.hv3d(Fg[keep], REF3), igd=O.igd(Fg[keep], R3), X=G))
    hn, hp = [d["hv"] for d in nsga], [d["hv"] for d in pso]
    mw = mannwhitneyu(hn, hp, alternative="two-sided")
    runs = [dict(method="NSGA-II default (80 x 60)", evaluations=4880, seed=d["seed"], hv=d["hv"], igd=d["igd"]) for d in nsga]
    runs += [dict(method="PSO budget-matched (20 x 48 x 5)", evaluations=4800, seed=d["seed"], hv=d["hv"], igd=d["igd"]) for d in pso]
    for name, (popn, gens) in {"pilot (20 x 10)": (20, 10), "high-fidelity (120 x 100)": (120, 100)}.items():
        for seed in range(1000, 1010):
            _, Ff, _ = O.nsga2(fobj, O.LB, O.UB, pop=popn, gens=gens, seed=seed)
            runs.append(dict(method=f"NSGA-II {name}", evaluations=popn + popn * gens, seed=seed, hv=O.hv3d(Ff, REF3), igd=O.igd(Ff, R3)))
    for seed in range(2000, 2010):
        G = np.array([O.pso_weighted(fobj, O.LB, O.UB, w, swarm=50, iters=100, seed=seed * 10 + k) for k, w in enumerate(W)])
        Fg = fobj(G)
        keep = O.nondominated(Fg)
        runs.append(dict(method="PSO default (50 x 100 x 5)", evaluations=25000, seed=seed, hv=O.hv3d(Fg[keep], REF3), igd=O.igd(Fg[keep], R3)))
    runs = pd.DataFrame(runs)
    runs.to_csv(out / "optimizer_runs.csv", index=False)
    run_tab = runs.groupby("method").agg(evaluations=("evaluations", "first"), hv_mean=("hv", "mean"), hv_sd=("hv", "std"),
                                         igd_mean=("igd", "mean")).sort_values("hv_mean", ascending=False)
    run_tab["hv_rel"] = run_tab.hv_mean / hv_true

    # 4. grid searches
    def grid(qs, rs):
        Q, Rr, E = np.meshgrid(np.array(qs, float), np.array(rs, float), np.arange(3), indexing="ij")
        s, b, t = sur(Q.ravel(), Rr.ravel(), E.ravel())
        F = O.normalise(s, b, t)
        k = O.nondominated(F)
        return dict(points=int(len(F)), hv=O.hv3d(F[k], REF3), igd=O.igd(F[k], R3))
    coarse = grid([30, 50, 70, 90], [0.5, 0.75, 1.0])
    dense = grid(list(range(10, 96, 5)), [round(v, 2) for v in np.arange(0.1, 1.01, 0.1)])

    # 5. decision sheet on the true optimum (opt-set means)
    def cheapest(target, k):
        sel = np.where((MX["e"] == k) & (MX["ssim"] >= target))[0]
        return None if not len(sel) else int(sel[np.argmin(MX["bpp"][sel])])
    picks = []
    for target in (0.80, 0.90):
        for k, m in enumerate(O.ENH):
            j = cheapest(target, k)
            if j is not None:
                picks.append(dict(label=f"Cheapest at SSIM >= {target:.2f}, {m}", j=j))
    for k, m in ((0, "none"), (2, "hybrid")):
        j = cheapest(0.82, k)
        if j is not None:
            picks.append(dict(label=f"Cheapest at SSIM >= 0.82 (0.02 margin), {m}", j=j))
    feas = np.where(MX["ms"] <= 500)[0]
    picks.append(dict(label="Max SSIM within 500 ms processing", j=int(feas[np.argmax(MX["ssim"][feas])])))
    idx = fr["hybrid"]
    x, y = np.minimum(MX["bpp"][idx] / 4, 1), 1 - MX["ssim"][idx]
    a, b = np.array([x[0], y[0]]), np.array([x[-1], y[-1]])
    pts = np.stack([x, y], 1) - a
    d = np.abs((b - a)[0] * pts[:, 1] - (b - a)[1] * pts[:, 0]) / np.linalg.norm(b - a)
    picks.append(dict(label="Knee of the hybrid front", j=int(idx[np.argmax(d)])))
    for p in picks:
        j = p.pop("j")
        p.update(q=int(MX["q"][j]), r=float(MX["r"][j]), e=O.ENH[int(MX["e"][j])], ssim_opt=float(MX["ssim"][j]),
                 bpp_opt=float(MX["bpp"][j]), ms_opt=float(MX["ms"][j]))
    base = []
    for name, (q, r) in BASELINES.items():
        s0, b0, _ = sur([q], [r], [0])
        j = cheapest(float(s0[0]), 2)
        base.append(dict(name=name, q=q, r=r, ssim_opt=float(s0[0]), bpp_opt=float(b0[0]), hybrid_q=int(MX["q"][j]),
                         hybrid_r=float(MX["r"][j]), hybrid_ssim=float(MX["ssim"][j]), hybrid_bpp=float(MX["bpp"][j]),
                         bits_saved=float(1 - MX["bpp"][j] / b0[0])))

    # 6. exact check on the 14 held-out images
    settings = [(p["label"], p["q"], p["r"], p["e"]) for p in picks]
    for bl in base:
        settings += [(f"{bl['name']}, no enhancement", bl["q"], bl["r"], "none"),
                     (f"{bl['name']} quality via hybrid", bl["hybrid_q"], bl["hybrid_r"], "hybrid")]
    enh = {m: Enhancer(m) for m in O.ENH}
    rows = []
    for n, i in enumerate(C.KODAK_TEST + C.KODAK_EXTRA):
        img = P.load_rgb(C.kodak_path(i))
        H, W = img.shape[:2]
        _, dec = P.transmit(img, 50, 0.5)
        for e in enh.values():
            e(dec, 50, 0.5, (W, H))
        for label, q, r, m in settings:
            data, dec = P.transmit(img, q, r)
            t0 = time.perf_counter()
            o = enh[m](dec, q, r, (W, H))
            rows.append(dict(image=i, set="test" if i in C.KODAK_TEST else "extra", label=label, q=q, r=r, e=m,
                             ssim=P.ssim_rgb_fast(img, o), bpp=P.bpp(len(data), W, H),
                             ms=(time.perf_counter() - t0) * 1e3))
    ex = pd.DataFrame(rows)
    ex.to_csv(out / "heldout_settings.csv", index=False)
    held = []
    for label, g in ex.groupby("label", sort=False):
        m, lo, hi = ci95(g.ssim)
        held.append(dict(label=label, q=int(g.q.iloc[0]), r=float(g.r.iloc[0]), e=g.e.iloc[0], ssim14=m, ci_lo=lo,
                         ci_hi=hi, ssim_test6=float(g[g.set == "test"].ssim.mean()), bpp14=float(g.bpp.mean()),
                         ms_median=float(g.ms.median())))
    held = pd.DataFrame(held)
    held.to_csv(out / "decision_sheet_heldout.csv", index=False)
    pairs = [(f"{bl['name']}, no enhancement", f"{bl['name']} quality via hybrid") for bl in base]
    pairs += [(f"Cheapest at SSIM >= {t:.2f}, none", f"Cheapest at SSIM >= {t:.2f}, hybrid") for t in (0.80, 0.90)]
    tests = []
    for a_lab, b_lab in pairs:
        A = ex[ex.label == a_lab].sort_values("image")
        B = ex[ex.label == b_lab].sort_values("image")
        d = B.bpp.values - A.bpp.values
        sw = float(shapiro(d).pvalue)
        pv = float(ttest_rel(B.bpp.values, A.bpp.values).pvalue) if sw > 0.05 else float(wilcoxon(d).pvalue)
        tests.append(dict(reference=a_lab, recommended=b_lab, shapiro_p=sw, test="paired t-test" if sw > 0.05 else "Wilcoxon",
                          p=pv, bits_saved=float(1 - B.bpp.mean() / A.bpp.mean()), dssim=float((B.ssim.values - A.ssim.values).mean()),
                          fewer_bits_on=int((d < 0).sum()), n=len(d)))
    order = np.argsort([t_["p"] for t_ in tests])
    run_max = 0.0
    for rank_, k in enumerate(order):
        run_max = max(run_max, min(1.0, (len(tests) - rank_) * tests[k]["p"]))
        tests[k]["p_holm"] = run_max
    tests = pd.DataFrame(tests)
    tests.to_csv(out / "baseline_tests.csv", index=False)

    # 7. save
    union = np.vstack([d["X"] for d in nsga])
    q, r, e = O.decode(union)
    s, bb, t = sur(q, r, e)
    pd.DataFrame(dict(q=q, r=r, e=[O.ENH[k] for k in e], ssim=s, bpp=bb, ms=t)).drop_duplicates().to_csv(
        out / "nsga_union_front.csv", index=False)
    summ = dict(
        reference=dict(settings=int(len(FX)), front_points=int(len(R3)), hv=hv_true, hv2d=hv2),
        nsga2=dict(hv_mean=float(np.mean(hn)), hv_min=float(np.min(hn)), hv_max=float(np.max(hn)),
                   hv_rel=float(np.mean(hn) / hv_true), igd_mean=float(np.mean([d["igd"] for d in nsga])),
                   evaluations=80 + 60 * 80),
        pso=dict(hv_mean=float(np.mean(hp)), hv_rel=float(np.mean(hp) / hv_true),
                 igd_mean=float(np.mean([d["igd"] for d in pso])), evaluations=5 * 960),
        nsga_vs_pso=dict(mannwhitney_u=float(mw.statistic), p=float(mw.pvalue), cliffs_delta=O.cliffs_delta(hn, hp)),
        grids=dict(coarse=coarse, dense=dense, coarse_rel=coarse["hv"] / hv_true, dense_rel=dense["hv"] / hv_true),
        front_shift_bits_saved=shift, picks=picks, baselines=base,
        optimizer_configs=run_tab.reset_index().to_dict("records"), baseline_tests=tests.to_dict("records"),
        surrogate_validation=json.load(open(out / "surrogate_validation.json")))
    json.dump(summ, open(out / "opt_summary.json", "w"), indent=1, default=float)

    # 8. figures
    fig, ax = plt.subplots(figsize=(6.4, 4.2))
    for m in O.ENH:
        ax.plot(MX["bpp"][fr[m]], MX["ssim"][fr[m]], color=COL[m], lw=2 if m == "hybrid" else 1.4,
                label={"none": "No enhancement (current)", "classical": "Traditional DIP", "hybrid": "Hybrid DIP+DL+Opt"}[m])
    for bl in base:
        ax.scatter(bl["bpp_opt"], bl["ssim_opt"], marker="x", color="#14213d", zorder=4)
        ax.annotate(bl["name"].split()[0], (bl["bpp_opt"], bl["ssim_opt"]), xytext=(4, -10), textcoords="offset points",
                    fontsize=7)
    for p in picks:
        if p["label"].startswith("Cheapest at SSIM >= 0.80"):
            ax.scatter(p["bpp_opt"], p["ssim_opt"], marker="*", s=90, color=COL[p["e"]], edgecolor="#14213d", zorder=5)
    for p in picks:
        if p["label"].startswith("Knee"):
            ax.scatter(p["bpp_opt"], p["ssim_opt"], marker="D", s=40, color="#ffffff", edgecolor=COL["hybrid"], zorder=6)
            ax.annotate("knee", (p["bpp_opt"], p["ssim_opt"]), xytext=(-24, 6), textcoords="offset points", fontsize=7)
    ax.axhline(0.80, color="#999999", ls="--", lw=0.8)
    ax.set_xscale("log")
    ax.set_xlabel("bits per pixel (mean of 10 optimisation images)")
    ax.set_ylabel("SSIM after enhancement")
    ax.set_title("Optimised fronts over (q, r) for each enhancer; x = deck baselines")
    ax.grid(alpha=0.25, which="both")
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(C.OUT / "figures" / "fig_opt_fronts.png", dpi=300)
    plt.close(fig)
    fig, ax = plt.subplots(figsize=(6.0, 3.6))
    L = np.array([d["log"] for d in nsga])
    g = np.arange(1, L.shape[1] + 1)
    ax.fill_between(g, L.min(0), L.max(0), color=COL["hybrid"], alpha=0.2)
    ax.plot(g, L.mean(0), color=COL["hybrid"], label="NSGA-II (mean, min-max of 10 runs)")
    for val, lab, ls in ((hv_true, "Exhaustive optimum (23,478 settings)", "-"), (np.mean(hp), "PSO, budget-matched", "--"),
                         (dense["hv"], "Dense grid (540)", ":"), (coarse["hv"], "Coarse grid (36)", "-.")):
        ax.axhline(val, color="#14213d", ls=ls, lw=1, label=lab)
    ax.set_xlabel("generation")
    ax.set_ylabel("hypervolume (ref. point 1.1)")
    ax.legend(frameon=False, fontsize=7)
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(C.OUT / "figures" / "fig_opt_hv.png", dpi=300)
    plt.close(fig)
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.6))
    meths = list(run_tab.index)
    for a, col, lab in ((ax[0], "hv", "hypervolume (higher is better)"), (ax[1], "igd", "IGD to the exhaustive front (lower is better)")):
        a.boxplot([runs[runs.method == m][col].values for m in meths], vert=False)
        a.set_yticks(range(1, len(meths) + 1))
        a.set_yticklabels(meths if a is ax[0] else [""] * len(meths), fontsize=7)
        a.set_xlabel(lab)
        a.grid(alpha=0.25)
    ax[0].axvline(hv_true, color="#14213d", lw=0.8, ls="--")
    fig.tight_layout()
    fig.savefig(C.OUT / "figures" / "fig_opt_boxplots.png", dpi=300)
    plt.close(fig)
    qg, rg = np.arange(10, 96), np.round(np.arange(10, 101) / 100, 2)
    Qm, Rm = np.meshgrid(qg, rg, indexing="ij")
    maps = {}
    for k, m in ((0, "none"), (2, "hybrid")):
        s_, b_, _ = sur(Qm.ravel(), Rm.ravel(), np.full(Qm.size, k))
        maps[m] = (s_.reshape(Qm.shape), b_.reshape(Qm.shape))
    fig, ax = plt.subplots(1, 3, figsize=(12, 3.4))
    for a, (dat, t, cm) in zip(ax, [(maps["none"][0], "SSIM, no enhancement", "viridis"),
                                     (maps["hybrid"][0] - maps["none"][0], "SSIM gain of the hybrid", "Blues"),
                                     (np.log10(maps["none"][1]), "log10 bits per pixel", "magma")]):
        im = a.imshow(dat, origin="lower", aspect="auto", cmap=cm, extent=[rg[0], rg[-1], qg[0], qg[-1]])
        a.set_xlabel("resize ratio r")
        a.set_ylabel("JPEG quality q")
        a.set_title(t)
        fig.colorbar(im, ax=a, shrink=0.85)
    fig.tight_layout()
    fig.savefig(C.OUT / "figures" / "fig_opt_heatmaps.png", dpi=300)
    plt.close(fig)
    pd.set_option("display.width", 220)
    print(run_tab.round(4).to_string())
    print(tests.round(4).to_string())
    print(json.dumps({k: summ[k] for k in ("reference", "nsga2", "pso", "nsga_vs_pso", "grids")}, indent=1, default=float))
    print(json.dumps(shift, indent=1))
    print(pd.DataFrame(picks).round(4).to_string())
    print(pd.DataFrame(base).round(4).to_string())
    print(held.round(4).to_string())


if __name__ == "__main__":
    main()
