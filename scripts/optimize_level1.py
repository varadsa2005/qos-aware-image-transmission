"""Level 1: exact fronts for every network, the policy table, and the comparisons with what exists today.

For each network in configs/networks.json that has a transfer table:
  * every setting (q, r, receiver, payload, window, retries) is scored from the image cache and the table,
    and the exact Pareto front is kept;
  * the team's threshold controller (S0) is run through NS-3 in legacy mode on the same images and compared with
    the front;
  * the project's NSGA-II is run on the same problem at 8 (the team's default), 220, 1,000 and 4,880 evaluations;
  * parts of the decision are frozen one at a time to show which ones matter.
Fronts of the optimised networks form the policy table; fronts of the unseen networks are kept as oracles.

    python scripts/optimize_level1.py              # about 3 minutes
Writes outputs/policy/policy_table.json, outputs/level1/fronts.json and outputs/level1/summary.json."""
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from smartqos_dl import config as C, level1 as L1, netsim as N, optimize as O, pareto as PF, systems as S, tables as T  # noqa: E402

BUDGETS = (("team default (4 x 1)", 4, 1), ("20 x 10", 20, 10), ("40 x 24", 40, 24), ("80 x 60", 80, 60))
SEEDS = range(10)


def s0_on(cache, net_name, seeds=T.SEEDS):
    """The team's controller on one network: stop-and-wait in legacy mode, real file sizes, `seeds` runs each."""
    s = S.s0_setting(S.context_of(net_name))
    a, b = int(np.where(L1.QG == s["q"])[0][0]), int(np.argmin(np.abs(L1.RG - s["r"])))
    e = L1.ENH.index(s["receiver"])
    rows = [(int(cache.nbytes[i, a, b]), s["payload"], 1, s["retries"], run) for i in range(len(cache.ids))
            for run in range(1, seeds + 1)]
    df = N.sweep(net_name, rows, legacy=True, timeout_ms=s["timeout_ms"])
    ok = df["complete"].to_numpy().reshape(len(cache.ids), seeds).astype(bool)
    end = np.where(df["complete"] == 1, df["rx_complete_ms"], df["sender_ms"]).reshape(len(cache.ids), seeds)
    wire = df["wire_bytes"].to_numpy().reshape(len(cache.ids), seeds)
    exp_ssim = float((ok.mean(1) * cache.ssim[:, a, b, e]).mean())
    t95 = float(np.percentile(end, 95, axis=1).mean() + cache.cpu_ms[:, a, b, e].mean())
    bpp = float((wire.mean(1) * 8.0 / cache.pixels).mean())
    return dict(setting=s, exp_ssim=exp_ssim, t95_ms=t95, wire_bpp=bpp, p_ok=float(ok.mean()),
                ssim_if_delivered=float(cache.ssim[:, a, b, e].mean()))


def against_front(s0, front):
    """What the exact front offers relative to S0."""
    no_worse = [p for p in front if p["t95_ms"] <= s0["t95_ms"] and p["wire_bpp"] <= s0["wire_bpp"]]
    same_q = [p for p in front if p["exp_ssim"] >= s0["exp_ssim"]]
    best = max(no_worse, key=lambda p: p["exp_ssim"]) if no_worse else None
    fast = min(same_q, key=lambda p: p["t95_ms"]) if same_q else None
    lean = min(same_q, key=lambda p: p["wire_bpp"]) if same_q else None
    out = dict(dominated=best is not None and best["exp_ssim"] > s0["exp_ssim"])
    if best:
        out["best_ssim_no_slower_no_more_bits"] = best
        out["ssim_gain"] = best["exp_ssim"] - s0["exp_ssim"]
    if fast:
        out["fastest_at_same_ssim"] = fast
        out["latency_ratio"] = s0["t95_ms"] / fast["t95_ms"]
    if lean:
        out["fewest_bits_at_same_ssim"] = lean
        out["bits_ratio"] = s0["wire_bpp"] / lean["wire_bpp"]
    return out


def nsga2_runs(F, shape, hv):
    """The project's NSGA-II (unchanged operators) on the same problem; settings are coded as real indices."""
    ub = np.array(shape, float) - 1e-6
    out = {}
    for name, pop, gens in BUDGETS:
        ret, arch, secs = [], [], []
        for seed in SEEDS:
            calls = []

            def fobj(X):
                idx = np.ravel_multi_index(np.floor(X).astype(int).T, shape)
                calls.append(F[idx])
                return F[idx]
            t0 = time.time()
            _, Ff, _ = O.nsga2(fobj, np.zeros(len(shape)), ub, pop=pop, gens=gens, seed=seed)
            secs.append(time.time() - t0)
            ret.append(hv(Ff))
            arch.append(hv(np.vstack(calls)))
        out[name] = dict(evaluations=pop * (gens + 1), hv_returned_mean=float(np.mean(ret)), hv_returned_min=float(np.min(ret)),
                         hv_archive_mean=float(np.mean(arch)), seconds_mean=float(np.mean(secs)))
    return out


def restrictions(ev, F, table, hv):
    """Hypervolume kept when part of the decision is frozen (everything else free)."""
    shape = ev["exp_ssim"].shape
    idx = np.indices(shape).reshape(len(shape), -1)
    w1 = int(np.where(table.windows == 1)[0][0])
    p1024 = int(np.where(table.payloads == 1024)[0][0])
    t1 = int(np.where(table.retries == 1)[0][0])
    cases = {
        "stop-and-wait only (window 1)": idx[4] == w1,
        "fixed transport (1,024 B, window 1, 1 retry)": (idx[3] == p1024) & (idx[4] == w1) & (idx[5] == t1),
        "one payload size (1,024 B)": idx[3] == p1024,
        "no retransmission (0 retries)": idx[5] == 0,
        "no receiver repair": idx[2] == 0,
        "hybrid repair always": idx[2] == 2,
    }
    return {k: round(hv(F[m]), 4) for k, m in cases.items()}


def main():
    cache = L1.ImageCache.load("sandbox")
    out_dir = C.OUT / "level1"
    out_dir.mkdir(parents=True, exist_ok=True)
    fronts, summary, policy = {}, {}, {}
    for name, net in N.networks().items():
        if not (T.DIR / f"{name}.npz").exists():
            print(f"{name}: no transfer table (python scripts/build_tables.py {name}); skipped")
            continue
        table = T.Table(name)
        t0 = time.time()
        sol = L1.solve(cache, table)
        t_exact = time.time() - t0
        F, front = sol["F"], sol["front"]
        norm = PF.Normaliser(F[sol["front_idx"]])
        hv_ref = PF.hypervolume(F[sol["front_idx"]], norm)
        hv = lambda A: PF.hypervolume(A, norm) / hv_ref  # noqa: E731
        ev = L1.evaluate(cache, table)
        s0 = s0_on(cache, name)
        row = dict(role=net.get("role"), settings=sol["settings"], front_points=len(front), exact_seconds=round(t_exact, 2),
                   s0=s0, s0_vs_front=against_front(s0, front), frozen=restrictions(ev, F, table, hv),
                   front_use=dict(window={int(w): sum(p["window"] == w for p in front) for w in table.windows},
                                  retries={int(t): sum(p["retries"] == t for p in front) for t in table.retries},
                                  payload={int(p_): sum(p["payload"] == p_ for p in front) for p_ in table.payloads},
                                  receiver={e: sum(p["receiver"] == e for p in front) for e in L1.ENH}))
        if net.get("role") == "optimise":
            row["nsga2"] = nsga2_runs(F, ev["exp_ssim"].shape, hv)
            policy[name] = sol
        fronts[name] = front
        summary[name] = row
        g = row["s0_vs_front"]
        print(f"{name}: {sol['settings']} settings, {len(front)} front points, exact in {t_exact:.2f} s | S0 SSIM "
              f"{s0['exp_ssim']:.3f} at {s0['t95_ms']:.0f} ms, {s0['wire_bpp']:.3f} bpp -> front: "
              f"+{g.get('ssim_gain', float('nan')):.3f} SSIM, or {g.get('latency_ratio', float('nan')):.1f}x faster, or "
              f"{g.get('bits_ratio', float('nan')):.2f}x fewer bits", flush=True)
    L1.save_policy(policy)
    json.dump(fronts, open(out_dir / "fronts.json", "w"), default=lambda o: o.item() if hasattr(o, "item") else str(o))
    json.dump(dict(images=len(cache.ids), image_ids=[str(i) for i in cache.ids], networks=summary),
              open(out_dir / "summary.json", "w"), indent=1, default=lambda o: o.item() if hasattr(o, "item") else str(o))
    print(f"policy table: {sorted(policy)} -> {C.OUT / 'policy' / 'policy_table.json'}")


if __name__ == "__main__":
    main()
