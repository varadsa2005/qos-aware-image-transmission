"""The team's five-variable problem (q, r, repair, payload, retries) of scripts/run_network_optimization.py,
solved two ways: exact enumeration (image cache x the NS-3-checked stop-and-wait model) and NSGA-II as the team
runs it.  Objectives, all minimised: 1 - E[success x SSIM], E[completion time | complete] + repair ms,
wire bits per pixel.  Writes results/joint_exact.json.  About 5 minutes."""
import json
import time

import numpy as np
import _paths
from smartqos_dl import optimize as O
from audited_optimizers import Normaliser
from sw_model import transfer_stats
from fastnd import nondominated3

PIX = 768 * 512
sur = O.Surrogate(_paths.need_cache())


def objectives(q, r, e, pay, ret, sc):
    s, b, t = sur.per_image(q, r, e)                       # (n, images)
    p_ok, dur, wire = transfer_stats(b * PIX / 8.0, pay[:, None], ret[:, None], sc)
    return np.stack([1 - (p_ok * s).mean(1), dur.mean(1) + t.mean(1), (wire * 8 / PIX).mean(1)], 1)


out = {}
for sc in ("good", "moderate", "poor"):
    t0 = time.time()
    q = np.arange(10, 96, dtype=float)
    r = np.round(np.arange(10, 101) / 100.0, 2)
    PAY, RET = np.array([256, 512, 768, 1024, 1200], float), np.arange(4, dtype=float)
    G = np.array(np.meshgrid(q, r, np.arange(3), PAY, RET, indexing="ij")).reshape(5, -1).T
    F = np.vstack([objectives(G[i:i + 50000, 0], G[i:i + 50000, 1], G[i:i + 50000, 2].astype(int), G[i:i + 50000, 3],
                              G[i:i + 50000, 4], sc) for i in range(0, len(G), 50000)])
    t_eval = time.time() - t0
    nd = nondominated3(F)
    front = F[nd]
    norm = Normaliser(front)
    REF = np.full(3, 1.1)
    hv_ref = O.hv3d(norm(front), REF)
    t_exact = time.time() - t0
    hv = lambda A: O.hv3d(norm(A[nondominated3(A)]), REF) / hv_ref  # noqa: E731
    lb = np.array([9.5, 0.10, 0.0, 256.0, 0.0])
    ub = np.array([95.499, 1.00, 2.999, 1200.0, 3.0])

    def fobj(X):
        qq, rr, ee = O.decode(X[:, :3])
        return objectives(qq, rr, ee, np.rint(X[:, 3]), np.floor(X[:, 4] + 0.5), sc)

    runs = {}
    for name, pop, gens in (("team default (4 x 1)", 4, 1), ("20 x 10", 20, 10), ("40 x 24", 40, 24), ("80 x 60", 80, 60)):
        hvs, ts = [], []
        for seed in range(10):
            calls = []

            def rec(X):
                Fx = fobj(X)
                calls.append(Fx)
                return Fx
            t1 = time.time()
            _, Ff, _ = O.nsga2(rec, lb, ub, pop=pop, gens=gens, seed=seed)
            ts.append(time.time() - t1)
            hvs.append((hv(Ff), hv(np.vstack(calls))))
        hvs = np.array(hvs)
        runs[name] = dict(evaluations=pop * (gens + 1), hv_returned_mean=float(hvs[:, 0].mean()),
                          hv_returned_min=float(hvs[:, 0].min()), hv_archive_mean=float(hvs[:, 1].mean()),
                          wall_s_mean=float(np.mean(ts)))
    out[sc] = dict(settings=int(len(G)), front_points=int(nd.sum()), enumeration_s=round(t_eval, 2),
                   exact_total_s=round(t_exact, 2),
                   front_by_payload={int(p): int((G[nd, 3] == p).sum()) for p in PAY},
                   front_by_retries={int(k): int((G[nd, 4] == k).sum()) for k in RET}, nsga2=runs)
    print(sc, json.dumps(out[sc]), flush=True)
json.dump(out, open(_paths.RESULTS / "joint_exact.json", "w"), indent=1)
