"""Audited optimisers used by the comparison scripts (research plan, Sections 2A and 3).
The project's smartqos_dl/optimize.py is not modified: its functions are imported unchanged, and the
audited variants below fix A1 (score archives), A4 (mixed-variable operators, no repeated settings)
and A6 (no capped objectives)."""
import numpy as np
import _paths  # noqa: F401  (puts the project root on sys.path)
from smartqos_dl.optimize import (LB, UB, decode, nd_sort, crowding, nondominated, hv3d, _sbx, _poly,  # noqa: F401
                                  Surrogate, nsga2, pso_weighted, image_side_weights, DECK_WEIGHTS)

def raw_objectives(ssim, bpp, ms):
    """Un-capped objectives (1 - SSIM, bpp, ms), all minimised (audit fix A6: no min(., 1) caps)."""
    return np.stack([1 - np.asarray(ssim, float), np.asarray(bpp, float), np.asarray(ms, float)], 1)


class Normaliser:
    """Maps objectives to [0, 1] between the ideal and nadir points of a reference front."""

    def __init__(self, front):
        front = np.asarray(front, float)
        self.lo, self.hi = front.min(0), front.max(0)
        self.span = np.where(self.hi > self.lo, self.hi - self.lo, 1.0)

    def __call__(self, F):
        return (np.asarray(F, float) - self.lo) / self.span


def igd_plus(A, R):
    """IGD+ (Ishibuchi et al., EMO 2015): mean over reference points r of min_a ||max(a - r, 0)||."""
    A, R = np.asarray(A, float), np.asarray(R, float)
    out = 0.0
    for s in range(0, len(R), 2000):                     # chunked to bound memory
        d = np.maximum(A[None, :, :] - R[s:s + 2000, None, :], 0.0)
        out += np.sqrt((d ** 2).sum(-1)).min(1).sum()
    return float(out / len(R))


def a12(a, b):
    """Vargha-Delaney A12: probability that a draw from a exceeds a draw from b (ties count half)."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    return float(((a[:, None] > b[None, :]).sum() + 0.5 * (a[:, None] == b[None, :]).sum()) / (a.size * b.size))


def setting_keys(X):
    """Decoded, hashable settings (q, r in hundredths, e): two genomes with one key are one setting."""
    q, r, e = decode(np.asarray(X)[:, :3])
    return list(zip(q.astype(int).tolist(), np.rint(r * 100).astype(int).tolist(), e.tolist()))


def _random_mixed(rng, lb, ub, n, cat, n_cat):
    X = lb + rng.random((n, len(lb))) * (ub - lb)
    for j, k in zip(cat, n_cat):
        X[:, j] = rng.integers(0, k, n) + 0.5             # categorical genes sit at k + 0.5 (decode floors)
    return X


def _mutate_mixed(X, rng, lb, ub, cont, cat, n_cat, pm, eta):
    X = X.copy()
    if cont:
        X[:, cont] = _poly(X[:, cont], rng, lb[cont], ub[cont], pm, eta)
    for j, k in zip(cat, n_cat):                         # random reset, never an ordered step
        hit = rng.random(len(X)) < pm
        X[hit, j] = rng.integers(0, k, int(hit.sum())) + 0.5
    return X


def nsga2_mixed(fobj, lb, ub, cat=(2,), n_cat=(3,), pop=80, gens=60, seed=0, pc=0.9, eta_c=15,
                pm=None, eta_m=20, hv_fn=None, keys=setting_keys, max_tries=25):
    """NSGA-II with mixed-variable operators and no duplicate evaluations (audit fix A4).

    Continuous genes: SBX and polynomial mutation, as in nsga2().  Categorical genes: uniform
    crossover and random-reset mutation, so 'none < classical < hybrid' is never treated as an
    order.  A child whose decoded setting was already evaluated is mutated again, so every
    evaluation is a new setting.  Returns (X_front, F_front, hv_log, X_all, F_all)."""
    rng = np.random.default_rng(seed)
    lb, ub = np.asarray(lb, float), np.asarray(ub, float)
    d, cat = len(lb), list(cat)
    cont = [j for j in range(d) if j not in cat]
    pm = 1.0 / d if pm is None else pm
    seen = set()

    def unique(X):
        X = X.copy()
        for i in range(len(X)):
            for _ in range(max_tries):
                if keys(X[i:i + 1])[0] not in seen:
                    break
                X[i:i + 1] = _mutate_mixed(X[i:i + 1], rng, lb, ub, cont, cat, n_cat, 0.5, eta_m)
            else:
                X[i:i + 1] = _random_mixed(rng, lb, ub, 1, cat, n_cat)
            seen.add(keys(X[i:i + 1])[0])
        return X

    X = unique(_random_mixed(rng, lb, ub, pop, cat, n_cat))
    F = fobj(X)
    all_X, all_F, hv_log = [X], [F], []
    for _ in range(gens):
        rank = nd_sort(F)
        cd = np.zeros(pop)
        for r in np.unique(rank):
            idx = np.where(rank == r)[0]
            cd[idx] = crowding(F, idx)
        a, b = rng.integers(0, pop, (2, pop))
        better = (rank[a] < rank[b]) | ((rank[a] == rank[b]) & (cd[a] > cd[b]))
        P = X[np.where(better, a, b)]
        K = P.copy()
        if cont:
            K[:, cont] = _sbx(P[:, cont], rng, lb[cont], ub[cont], pc, eta_c)
        for i in range(0, pop - 1, 2):
            if rng.random() < pc:
                for j in cat:
                    if rng.random() < 0.5:
                        K[i, j], K[i + 1, j] = P[i + 1, j], P[i, j]
        K = unique(_mutate_mixed(K, rng, lb, ub, cont, cat, n_cat, pm, eta_m))
        FK = fobj(K)
        all_X.append(K)
        all_F.append(FK)
        XX, FF = np.vstack([X, K]), np.vstack([F, FK])
        rank = nd_sort(FF)
        sel = []
        for r in range(rank.max() + 1):
            idx = np.where(rank == r)[0]
            if len(sel) + len(idx) <= pop:
                sel.extend(idx.tolist())
            else:
                dd = crowding(FF, idx)
                sel.extend(idx[np.argsort(-dd, kind="stable")][: pop - len(sel)].tolist())
                break
        X, F = XX[sel], FF[sel]
        if hv_fn is not None:
            hv_log.append(hv_fn(F[nd_sort(F) == 0]))
    front = nd_sort(F) == 0
    return X[front], F[front], hv_log, np.vstack(all_X), np.vstack(all_F)


def _archive_update(AX, AF, X, F, size):
    """Merge, keep the non-dominated, drop duplicates, then trim the most crowded points."""
    X2, F2 = np.vstack([AX, X]), np.vstack([AF, F])
    _, u = np.unique(np.round(F2, 12), axis=0, return_index=True)
    u = np.sort(u)
    X2, F2 = X2[u], F2[u]
    keep = nondominated(F2)
    X2, F2 = X2[keep], F2[keep]
    while len(F2) > size:
        k = int(np.argmin(crowding(F2, np.arange(len(F2)))))
        X2, F2 = np.delete(X2, k, 0), np.delete(F2, k, 0)
    return X2, F2


def mopso(fobj, lb, ub, swarm=80, iters=61, seed=0, archive_size=100, w=0.4, c1=1.0, c2=1.0,
          mut=0.5, hv_fn=None):
    """Multi-objective PSO with an external archive (Coello, Pulido & Lechuga, IEEE TEVC 2004),
    using crowding-distance leader selection and archive truncation, plus the paper's shrinking
    mutation.  Unlike pso_weighted(), it returns its whole archive (audit fix A1).
    Evaluations = swarm * iters.  Returns (X_archive, F_archive, hv_log, F_all)."""
    rng = np.random.default_rng(seed)
    lb, ub = np.asarray(lb, float), np.asarray(ub, float)
    d = len(lb)
    X = lb + rng.random((swarm, d)) * (ub - lb)
    V = np.zeros_like(X)
    F = fobj(X)
    PX, PF = X.copy(), F.copy()
    AX, AF = _archive_update(np.empty((0, d)), np.empty((0, F.shape[1])), X, F, archive_size)
    all_F, hv_log = [F], []
    for t in range(1, iters):
        cdA = crowding(AF, np.arange(len(AF)))
        i1, i2 = rng.integers(0, len(AF), (2, swarm))
        lead = np.where(cdA[i1] >= cdA[i2], i1, i2)        # less crowded leader wins
        r1, r2 = rng.random((swarm, d)), rng.random((swarm, d))
        V = w * V + c1 * r1 * (PX - X) + c2 * r2 * (AX[lead] - X)
        X = X + V
        out = (X < lb) | (X > ub)
        X = np.clip(X, lb, ub)
        V[out] *= -1.0
        rate = (1.0 - t / iters) ** (5.0 / mut)
        hit = rng.random(swarm) < rate
        if hit.any():
            j = rng.integers(0, d, int(hit.sum()))
            span = (ub[j] - lb[j]) * rate
            X[hit, j] = np.clip(X[hit, j] + rng.uniform(-1, 1, int(hit.sum())) * span, lb[j], ub[j])
        F = fobj(X)
        all_F.append(F)
        new_dom = (F <= PF).all(1) & (F < PF).any(1)
        old_dom = (PF <= F).all(1) & (PF < F).any(1)
        upd = new_dom | (~new_dom & ~old_dom & (rng.random(swarm) < 0.5))
        PX[upd], PF[upd] = X[upd], F[upd]
        AX, AF = _archive_update(AX, AF, X, F, archive_size)
        if hv_fn is not None:
            hv_log.append(hv_fn(AF))
    return AX, AF, hv_log, np.vstack(all_F)


def sobol_search(fobj, lb, ub, n, seed=0):
    """Scrambled Sobol sampling of n points: the no-model baseline. Returns (X_front, F_front, F_all)."""
    from scipy.stats import qmc
    lb, ub = np.asarray(lb, float), np.asarray(ub, float)
    m = int(np.ceil(np.log2(max(n, 2))))
    S = qmc.Sobol(len(lb), scramble=True, seed=seed).random_base2(m)[:n]
    X = lb + S * (ub - lb)
    F = fobj(X)
    k = nondominated(F)
    return X[k], F[k], F
