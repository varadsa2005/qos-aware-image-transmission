"""Level 2: the coupled problem (partial delivery with deadlines), hypotheses H2 and H3.

On one network, every optimiser gets the same evaluator (same images, same NS-3 seeds) and the same budget:
    bo_warm     constrained qLogNEHVI, started from the Level-1 policy front (the recommended method)
    bo_cold     constrained qLogNEHVI, started from Sobol points
    nsga2_int   NSGA-II with integer genes and no repeated settings
    nsga2       the project's NSGA-II, unchanged operators
    sobol       scrambled Sobol sampling
Scores: hypervolume of each run's feasible evaluations, as a share of the front of everything any run found
(normalised between that front's ideal and nadir points), every 10 evaluations.

H2 compares the joint front with the decoupled (layered) one: the Level-1 policy points, which choose q, r and
the receiver from the image side and the transport for complete delivery, sent as baseline JPEGs that the
receiver waits for in full.  A bootstrap over the (image, seed) samples gives the interval of the difference.
Deadline view: best expected SSIM each design reaches within a fixed time.

    python scripts/optimize_level2.py --network poor --budget 80 --runs 3     # about 2.5 hours on one core
    python scripts/optimize_level2.py --network poor --max-minutes 100        # stop after 100 min; rerun to resume
The study is resumable: finished runs and every scored setting are kept in outputs/level2/<network>/state.pkl, so
the same command continues where it stopped (exit code 3 means "stopped at the time limit, run again").
Writes outputs/level2/<network>/runs.json, evaluations.json and summary.json."""
import os
os.environ.setdefault("OMP_NUM_THREADS", "1")
import argparse  # noqa: E402
import json  # noqa: E402
import pickle  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from smartqos_dl import config as C, level1 as L1, level2 as L2, level2_opt as OPT, pareto as PF, statx as X  # noqa: E402

METHODS = ("bo_warm", "bo_cold", "nsga2_int", "nsga2", "sobol")
JS = lambda o: o.item() if hasattr(o, "item") else str(o)  # noqa: E731  numpy values in JSON


def warm_start(network: str, n: int):
    """n Level-1 policy points spread along the front (by expected SSIM), as Level-2 index vectors."""
    pol = L1.load_policy()
    front = sorted(pol[network], key=lambda p: p["exp_ssim"])
    pick = np.unique(np.linspace(0, len(front) - 1, n).round().astype(int))
    return [L2.to_index(L2.level1_as_level2(front[i])) for i in pick]


def feasible_F(ev, keys):
    out = []
    for k in keys:
        r = ev.evaluate(L2.to_setting(k))
        if r["feasible"]:
            out.append(r["f"])
    return np.array(out) if out else np.empty((0, 3))


def F_from_samples(r, idx):
    """Objectives of one evaluated setting on a resample of its (image, seed) samples."""
    return np.array([1.0 - r["ssim"][idx].mean(), np.percentile(r["end_ms"][idx], 95) + r["cpu_ms"][idx].mean(),
                     r["bpp"][idx].mean()])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--network", default="poor")
    ap.add_argument("--budget", type=int, default=80)
    ap.add_argument("--runs", type=int, default=3)
    ap.add_argument("--methods", default=",".join(METHODS))
    ap.add_argument("--seeds", type=int, default=3, help="NS-3 seeds per image")
    ap.add_argument("--per-source", default="kodak:2,bsds500_train:2,coco128:2")
    ap.add_argument("--boot", type=int, default=1000)
    ap.add_argument("--max-minutes", type=float, default=0.0,
                    help="stop before starting a new run once this much time has passed (0: no limit)")
    a = ap.parse_args()
    per_source = {s.split(":")[0]: int(s.split(":")[1]) for s in a.per_source.split(",")}
    images = L2.images_for(per_source=per_source)
    ev = L2.Evaluator(a.network, images, seeds=tuple(range(1, a.seeds + 1)))
    out = C.OUT / "level2" / a.network
    out.mkdir(parents=True, exist_ok=True)
    init = warm_start(a.network, 20)
    runs, earlier_s = [], 0.0
    config = dict(network=a.network, budget=a.budget, seeds=a.seeds, images=[i for i, _ in images])
    state = out / "state.pkl"
    if state.exists():
        st = pickle.load(open(state, "rb"))
        if st["config"] == config:
            runs, earlier_s = st["runs"], st["seconds"]
            ev._res.update(st["res"])
            ev.evaluations, ev.transfers = st["evaluations"], st["transfers"]
            print(f"resuming: {len(runs)} runs done, {ev.evaluations} settings scored", flush=True)
        else:
            print("state.pkl belongs to another configuration: starting over", flush=True)
    done = {(r["method"], r["run"]) for r in runs}
    t_all = time.time()

    def save_state():
        pickle.dump(dict(config=config, runs=runs, res=ev._res, evaluations=ev.evaluations, transfers=ev.transfers,
                         seconds=earlier_s + time.time() - t_all), open(state, "wb"))
    for method in a.methods.split(","):
        for run in range(a.runs):
            if (method, run) in done:
                continue
            if a.max_minutes and (time.time() - t_all) / 60.0 > a.max_minutes:
                save_state()
                print(f"time limit of {a.max_minutes:.0f} min reached after {len(runs)} runs: run the same command "
                      "again to continue", flush=True)
                sys.exit(3)
            seed = 1000 * (METHODS.index(method) + 1) + run
            t0, n0, x0 = time.time(), ev.evaluations, ev.transfers
            model_s = None
            if method == "bo_warm":
                hist, model_s = OPT.run_bo(ev, a.budget, seed, init=init)
            elif method == "bo_cold":
                hist, model_s = OPT.run_bo(ev, a.budget, seed)
            elif method == "nsga2_int":
                hist = OPT.run_nsga2_int(ev, a.budget, seed)
            elif method == "nsga2":
                hist = OPT.run_nsga2(ev, a.budget, seed)
            else:
                hist = OPT.run_sobol(ev, a.budget, seed)
            runs.append(dict(method=method, run=run, history=[list(map(int, h)) for h in hist],
                             distinct=len(set(map(tuple, hist))), seconds=round(time.time() - t0, 1),
                             new_evaluations=ev.evaluations - n0, new_transfers=ev.transfers - x0, model_s_per_batch=model_s))
            print(f"{a.network} {method} run {run}: {len(hist)} evaluations ({runs[-1]['distinct']} distinct), "
                  f"{runs[-1]['seconds']:.0f} s, {ev.evaluations} settings scored so far", flush=True)
            json.dump(dict(network=a.network, runs=runs), open(out / "runs.json", "w"), default=JS)
            save_state()
    # ---------------------------------------------------------------- reference front and convergence
    all_keys = [k for k in ev._res if len(k) == len(L2.SPACE)]
    F_all = feasible_F(ev, all_keys)
    ref = F_all[PF.nondominated3(F_all)]
    norm = PF.Normaliser(ref)
    hv_ref = PF.hypervolume(ref, norm)
    hv = lambda F: PF.hypervolume(F, norm) / hv_ref if len(F) else 0.0  # noqa: E731
    curves = {}
    xs = sorted(set(range(10, a.budget + 1, 10)) | {a.budget})           # hypervolume every 10 evaluations
    for r in runs:
        h = [tuple(x) for x in r["history"]]
        c = [hv(feasible_F(ev, h[:n])) for n in xs]
        r["curve"] = c
        curves.setdefault(r["method"], []).append(c)
    conv = {}
    for m, cs in curves.items():
        A = np.array(cs)
        conv[m] = dict(runs=len(cs), evals=xs, median=np.median(A, 0).round(4).tolist(), min=A.min(0).round(4).tolist(),
                       max=A.max(0).round(4).tolist(),
                       evals_to_90=next((n for n, v in zip(xs, np.median(A, 0)) if v >= 0.9), None))
    final = {m: [c[-1] for c in cs] for m, cs in curves.items()}
    tests = []
    if "bo_warm" in final:
        for m in final:
            if m != "bo_warm" and len(final[m]) > 1:
                tests.append(dict(vs=m, a12=X.a12(final["bo_warm"], final[m]), p=X.mann_whitney(final["bo_warm"], final[m])))
        for t, p in zip(tests, X.holm([t["p"] for t in tests])):
            t["holm_p"] = p
    # ---------------------------------------------------------------- H2: joint against decoupled
    pol = L1.load_policy()[a.network]
    layered = [ev.evaluate(L2.level1_as_level2(p)) for p in pol]
    joint = [ev.evaluate(L2.to_setting(k)) for k in all_keys]
    joint = [r for r in joint if r["feasible"]] + [r for r in layered if r["feasible"]]
    layered = [r for r in layered if r["feasible"]]
    n_samples = len(images) * a.seeds
    rng = np.random.default_rng(C.MASTER_SEED)
    diffs = []
    for b in range(a.boot):
        idx = rng.integers(0, n_samples, n_samples) if b else np.arange(n_samples)
        Fj = np.array([F_from_samples(r, idx) for r in joint])
        Fl = np.array([F_from_samples(r, idx) for r in layered])
        nb = PF.Normaliser(Fj[PF.nondominated3(Fj)])
        hj = PF.hypervolume(Fj, nb)
        diffs.append((hj - PF.hypervolume(Fl, nb)) / hj)
    lo, hi = np.quantile(diffs[1:], [0.025, 0.975]) if a.boot > 1 else (np.nan, np.nan)
    by_deadline = {}
    for D in (500, 1000, 2000, 4000):
        best = lambda rs: max([1 - r["f"][0] for r in rs if r["f"][1] <= D] or [0.0])  # noqa: E731
        bj, bl = best(joint), best(layered)
        win = max((r for r in joint if r["f"][1] <= D), key=lambda r: 1 - r["f"][0], default=None)
        by_deadline[str(D)] = dict(joint_ssim=bj, layered_ssim=bl, joint_setting=(L2.result_row(win) if win else None))
    h2 = dict(hv_share_lost_by_layered=float(diffs[0]), ci95=[float(lo), float(hi)], holds=bool(lo > 0),
              layered_points=len(layered), joint_points=len(joint), best_ssim_within_deadline_ms=by_deadline)
    L2.save_results(out / "evaluations.json", ev)
    json.dump(dict(network=a.network, runs=runs), open(out / "runs.json", "w"), default=JS)
    summary = dict(network=a.network, budget=a.budget, runs_per_method=a.runs, images=[i for i, _ in images], seeds=a.seeds,
                   settings_scored=ev.evaluations, ns3_transfers=ev.transfers, seconds=round(earlier_s + time.time() - t_all, 1),
                   reference_front_points=int(len(ref)), convergence=conv, final_hv=final, tests=tests, h2=h2,
                   front_layouts={lay: int(sum(1 for k in all_keys if L2.to_setting(k)["layout"] == lay
                                               and ev.evaluate(L2.to_setting(k))["feasible"])) for lay in L2.LAYOUTS})
    json.dump(summary, open(out / "summary.json", "w"), indent=1, default=JS)
    print(json.dumps({m: (c["median"][-1], c["evals_to_90"]) for m, c in conv.items()}), flush=True)
    print("H2:", json.dumps({k: v for k, v in h2.items() if k != "best_ssim_within_deadline_ms"}), flush=True)
    for D, v in by_deadline.items():
        print(f"  within {D} ms: joint SSIM {v['joint_ssim']:.4f}, layered {v['layered_ssim']:.4f}", flush=True)


if __name__ == "__main__":
    main()
