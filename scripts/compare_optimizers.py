"""Fair optimiser comparison on the image-side problem (research-upgrade plan, Section 2A).

Fixes in this version, against scripts/run_optimization.py:
  A1  every method is scored on everything it found (its archive), not only on what it returns;
      the old weighted-sum PSO returned at most 5 points and is kept only as the previous baseline
  A4  NSGA-II uses mixed-variable operators (the enhancer is categorical) and never re-evaluates a setting
  A6  objectives are not capped; they are normalised between the ideal and nadir of the exhaustive front

Problem: q in 10..95, r in 0.10..1.00 (step 0.01), enhancer in {none, classical, hybrid}; objectives
(1 - SSIM, bpp, ms) from the exact-cache surrogate, mean over the 10 tuning images.  Because the
whole space has only 23,478 settings, the exhaustive front is the exact reference.

    python scripts/compare_optimizers.py            # ~10 min on one core
Writes outputs/opt/optimizer_comparison_runs.csv, optimizer_comparison.json and
outputs/figures/fig_optimizer_convergence.png."""
import json
import sys
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.stats import mannwhitneyu  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from smartqos_dl import config as C, optimize as O  # noqa: E402

REF = np.full(3, 1.1)
SEEDS = range(10)
BUDGETS = {"small": dict(pop=20, gens=10, swarm=20, iters=11, ws=(4, 11)),       # 220 evaluations
           "default": dict(pop=80, gens=60, swarm=80, iters=61, ws=(20, 48))}   # 4,880 (PSO-WS 4,800)


class Recorder:
    """Wraps the objective, counting calls and distinct settings."""

    def __init__(self, f):
        self.f, self.keys, self.F = f, [], []

    def __call__(self, X):
        F = self.f(X)
        self.keys.extend(O.setting_keys(X))
        self.F.append(F)
        return F

    def all(self):
        return np.vstack(self.F)


def main():
    out = C.OUT / "opt"
    sur = O.Surrogate(out / "cache_opt.npz")

    def fraw(X):
        q, r, e = O.decode(X)
        s, b, t = sur(q, r, e)
        return O.raw_objectives(s, b, t)

    # exact reference: all 23,478 settings
    q = np.arange(10, 96, dtype=float)
    r = np.round(np.arange(10, 101) / 100.0, 2)
    Q, Rr, E = np.meshgrid(q, r, np.arange(3), indexing="ij")
    s, b, t = sur(Q.ravel(), Rr.ravel(), E.ravel().astype(int))
    FX = O.raw_objectives(s, b, t)
    front = FX[O.nondominated(FX)]
    norm = O.Normaliser(front)
    Rn = norm(front)
    hv_ref = O.hv3d(Rn, REF)
    hv = lambda F: O.hv3d(norm(F), REF) / hv_ref        # share of the exhaustive front's hypervolume  # noqa: E731
    print(f"exhaustive: {len(FX)} settings, {len(front)} front points, normalised HV {hv_ref:.5f}", flush=True)

    rows, logs = [], {}
    t0 = time.time()
    for bname, cfg in BUDGETS.items():
        for seed in SEEDS:
            # NSGA-II exactly as before (float-coded enhancer, duplicates allowed)
            rec = Recorder(fraw)
            _, Ff, log = O.nsga2(rec, O.LB, O.UB, pop=cfg["pop"], gens=cfg["gens"], seed=1000 + seed,
                                 hv_fn=hv if bname == "default" else None)
            rows.append(score("NSGA-II, original operators", bname, seed, Ff, rec, hv, Rn, norm))
            logs.setdefault(("NSGA-II, original operators", bname), []).append(log)
            # NSGA-II with mixed-variable operators and no duplicates
            rec = Recorder(fraw)
            _, Ff, log, _, _ = O.nsga2_mixed(rec, O.LB, O.UB, pop=cfg["pop"], gens=cfg["gens"], seed=1000 + seed,
                                             hv_fn=hv if bname == "default" else None)
            rows.append(score("NSGA-II, mixed variables", bname, seed, Ff, rec, hv, Rn, norm))
            logs.setdefault(("NSGA-II, mixed variables", bname), []).append(log)
            # MOPSO with an external archive
            rec = Recorder(fraw)
            _, AF, log, _ = O.mopso(rec, O.LB, O.UB, swarm=cfg["swarm"], iters=cfg["iters"], seed=2000 + seed,
                                    hv_fn=hv if bname == "default" else None)
            rows.append(score("MOPSO, external archive", bname, seed, AF, rec, hv, Rn, norm))
            logs.setdefault(("MOPSO, external archive", bname), []).append(log)
            # the previous weighted-sum PSO: 5 global bests
            rec = Recorder(fraw)
            W = [O.image_side_weights(w) for w in O.DECK_WEIGHTS.values()]
            fn = lambda X: norm(rec(X))  # noqa: E731
            G = np.array([O.pso_weighted(fn, O.LB, O.UB, w, swarm=cfg["ws"][0], iters=cfg["ws"][1],
                                         seed=(2000 + seed) * 10 + k) for k, w in enumerate(W)])
            Fg = fraw(G)
            rows.append(score("PSO, weighted sum (previous)", bname, seed, Fg[O.nondominated(Fg)], rec, hv, Rn, norm))
            # Sobol sampling at the same budget
            n = cfg["pop"] * (cfg["gens"] + 1)
            rec = Recorder(fraw)
            _, Fs, FA = O.sobol_search(rec, O.LB, O.UB, n, seed=3000 + seed)
            rows.append(score("Sobol sampling", bname, seed, Fs, rec, hv, Rn, norm))
            if bname == "default":
                pre = [hv(FA[:k][O.nondominated(FA[:k])]) for k in range(cfg["pop"], n + 1, cfg["pop"])]
                logs.setdefault(("Sobol sampling", bname), []).append(pre[1:])
        print(f"budget {bname} done ({time.time() - t0:.0f}s)", flush=True)

    # grids, as reported before
    def grid(qs, rs):
        Qg, Rg, Eg = np.meshgrid(np.array(qs, float), np.array(rs, float), np.arange(3), indexing="ij")
        s, b, t = sur(Qg.ravel(), Rg.ravel(), Eg.ravel().astype(int))
        Fg = O.raw_objectives(s, b, t)
        Fg = Fg[O.nondominated(Fg)]
        return dict(evaluations=int(Qg.size), hv_share=hv(Fg), igd_plus=O.igd_plus(norm(Fg), Rn))
    grids = {"coarse grid (36)": grid([30, 50, 70, 90], [0.5, 0.75, 1.0]),
             "dense grid (540)": grid(list(range(10, 96, 5)), [round(v, 2) for v in np.arange(0.1, 1.01, 0.1)])}

    df = pd.DataFrame(rows)
    df.to_csv(out / "optimizer_comparison_runs.csv", index=False)
    summary = {"reference": dict(settings=int(len(FX)), front_points=int(len(front)), normalised_hv=hv_ref,
                                 normalisation=dict(ideal=norm.lo.tolist(), nadir=norm.hi.tolist())),
               "grids": grids, "methods": {}, "tests": {}}
    for (m, bname), g in df.groupby(["method", "budget"]):
        summary["methods"][f"{m} | {bname}"] = {
            "evaluations": int(g.evaluations.iloc[0]), "distinct_settings_mean": float(g.distinct.mean()),
            "returned_points_mean": float(g.returned_points.mean()),
            "hv_returned_mean": float(g.hv_returned.mean()), "hv_returned_sd": float(g.hv_returned.std(ddof=1)),
            "hv_archive_mean": float(g.hv_archive.mean()), "hv_archive_sd": float(g.hv_archive.std(ddof=1)),
            "igd_plus_archive_mean": float(g.igd_plus_archive.mean())}
    pairs = [("NSGA-II, mixed variables", "MOPSO, external archive"),
             ("NSGA-II, mixed variables", "NSGA-II, original operators"),
             ("MOPSO, external archive", "PSO, weighted sum (previous)"),
             ("NSGA-II, mixed variables", "Sobol sampling")]
    for bname in BUDGETS:
        ps, entries = [], []
        for a, b in pairs:
            x = df[(df.method == a) & (df.budget == bname)].hv_archive.values
            y = df[(df.method == b) & (df.budget == bname)].hv_archive.values
            p = float(mannwhitneyu(x, y, alternative="two-sided").pvalue)
            ps.append(p)
            entries.append(dict(a=a, b=b, median_a=float(np.median(x)), median_b=float(np.median(y)),
                                mann_whitney_p=p, a12=O.a12(x, y)))
        order = np.argsort(ps)                                # Holm within each budget
        adj, run = np.empty(len(ps)), 0.0
        for k, i in enumerate(order):
            run = max(run, min(1.0, (len(ps) - k) * ps[i]))
            adj[i] = run
        for e, pa in zip(entries, adj):
            e["holm_p"] = float(pa)
        summary["tests"][bname] = entries
    json.dump(summary, open(out / "optimizer_comparison.json", "w"), indent=1)

    fig, ax = plt.subplots(figsize=(6.4, 3.8))
    for m, col in (("NSGA-II, mixed variables", "#2f6bd6"), ("NSGA-II, original operators", "#8fb3f2"),
                   ("MOPSO, external archive", "#c9772f"), ("Sobol sampling", "#8a8f98")):
        L = np.array(logs[(m, "default")])
        ev = 80 + 80 * np.arange(1, L.shape[1] + 1)
        ax.plot(ev, L.mean(0), color=col, label=m)
        ax.fill_between(ev, L.min(0), L.max(0), color=col, alpha=0.15)
    ax.axhline(grids["dense grid (540)"]["hv_share"], color="#14213d", ls=":", lw=1, label="dense grid (540 points)")
    ax.set_xlabel("evaluations")
    ax.set_ylabel("share of the exhaustive front's hypervolume")
    ax.set_ylim(0.8, 1.005)
    ax.grid(alpha=0.25)
    ax.legend(frameon=False, fontsize=7.5, loc="lower right")
    fig.tight_layout()
    (C.OUT / "figures").mkdir(parents=True, exist_ok=True)
    fig.savefig(C.OUT / "figures" / "fig_optimizer_convergence.png", dpi=300)
    print(json.dumps({k: (round(v["hv_archive_mean"], 4), round(v["hv_returned_mean"], 4), int(v["returned_points_mean"]))
                      for k, v in summary["methods"].items()}, indent=1))
    print(json.dumps(grids, indent=1))


def score(method, budget, seed, F_returned, rec, hv, Rn, norm):
    FA = rec.all()
    arch = FA[O.nondominated(FA)]
    return dict(method=method, budget=budget, seed=seed, evaluations=int(len(FA)), distinct=len(set(rec.keys)),
                returned_points=int(len(F_returned)), hv_returned=hv(F_returned), hv_archive=hv(arch),
                igd_plus_archive=O.igd_plus(norm(arch), Rn))


if __name__ == "__main__":
    main()
