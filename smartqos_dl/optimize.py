"""Optimisation of the whole image path except the network (deck slides 5, 9, 14-16, 18, 21).

Decision variables
    q  JPEG quality        10..95 (integer)
    r  resize ratio        0.10..1.00 (step 0.01)
    e  enhancement         0 = none (current pipeline), 1 = classical DIP, 2 = hybrid DIP+DL+Opt
Objectives (all minimised, normalised to [0, 1] for hypervolume, reference point 1.1)
    1 - SSIM               quality loss after enhancement, scored against the ORIGINAL   (f1)
    min(bpp / 4, 1)        data cost, deck slide 15 normalisation                         (f3)
    min(ms / 1000, 1)      receiver processing time: the part of latency the image path adds (f2, image share)
The network objectives (f2 network latency, f4 residual loss, variables p and t) belong to the
teammate's simulator; `evaluate_with_network` shows exactly where it plugs in.

Fast evaluation: an exact cache of (image, q, r, e) on a 12 x 12 grid (built by
scripts/build_opt_cache.py from the real pipeline), interpolated bilinearly (log bpp, SSIM, ms)
and averaged over the 10 optimisation images, as the deck's evaluation step specifies.
"""
from __future__ import annotations

import numpy as np

ENH = ["none", "classical", "hybrid"]
Q_GRID = np.array([10, 15, 20, 25, 30, 40, 50, 60, 70, 80, 90, 95], float)
R_GRID = np.array([0.10, 0.15, 0.20, 0.25, 0.30, 0.40, 0.50, 0.60, 0.70, 0.80, 0.90, 1.00])
LB = np.array([9.5, 0.10, 0.0])
UB = np.array([95.499, 1.00, 2.999])
PIXELS = 768 * 512


def decode(X):
    q = np.clip(np.floor(X[:, 0] + 0.5), 10, 95)
    r = np.clip(np.round(X[:, 1], 2), 0.10, 1.00)
    e = np.clip(np.floor(X[:, 2]), 0, 2).astype(int)
    return q, r, e


class Surrogate:
    """Bilinear interpolation of the exact (image, q, r, e) cache."""

    def __init__(self, path):
        z = np.load(path)
        self.qg, self.rg = z["q"].astype(float), z["r"].astype(float)
        self.logb = np.log(z["bpp"])          # (I, nq, nr)
        self.S, self.T = z["ssim"], z["ms"]   # (E, I, nq, nr)
        self.images = z["images"]

    @staticmethod
    def _idx(grid, x):
        i = np.clip(np.searchsorted(grid, x, side="right") - 1, 0, len(grid) - 2)
        return i, np.clip((x - grid[i]) / (grid[i + 1] - grid[i]), 0.0, 1.0)

    def per_image(self, q, r, e):
        q, r = np.atleast_1d(np.asarray(q, float)), np.atleast_1d(np.asarray(r, float))
        e = np.atleast_1d(np.asarray(e, int))
        qi, tq = self._idx(self.qg, q)
        ri, tr = self._idx(self.rg, r)
        w = [(1 - tq) * (1 - tr), tq * (1 - tr), (1 - tq) * tr, tq * tr]
        corners = [(qi, ri), (qi + 1, ri), (qi, ri + 1), (qi + 1, ri + 1)]
        bpp = np.exp(sum(wk[:, None] * self.logb[:, a, b].T for wk, (a, b) in zip(w, corners)))
        ssim = sum(wk[:, None] * self.S[e, :, a, b] for wk, (a, b) in zip(w, corners))
        ms = sum(wk[:, None] * self.T[e, :, a, b] for wk, (a, b) in zip(w, corners))
        return ssim, bpp, ms                   # each (n, I)

    def __call__(self, q, r, e):
        s, b, t = self.per_image(q, r, e)
        return s.mean(1), b.mean(1), t.mean(1)


def normalise(ssim, bpp, ms):
    return np.stack([1 - ssim, np.minimum(bpp / 4.0, 1.0), np.minimum(ms / 1000.0, 1.0)], 1)


def evaluate(sur, X, fixed_e=None):
    q, r, e = decode(X)
    if fixed_e is not None:
        e = np.full_like(e, fixed_e)
    s, b, t = sur(q, r, e)
    return normalise(s, b, t), dict(q=q, r=r, e=e, ssim=s, bpp=b, ms=t)


def evaluate_with_network(sur, X, network):
    """Four-objective version for when the CN teammate's simulator is plugged in.
    X columns: q, r, e, p, t.  network(n_bytes, p, t) -> (latency_ms, residual_loss, success_rate),
    all arrays.  Failed deliveries score SSIM = 0, so expected SSIM = success_rate * SSIM.
    Not used here: the network model is the teammate's component."""
    q, r, e = decode(X[:, :3])
    s, b, t = sur(q, r, e)
    lat, loss, succ = network(b * PIXELS / 8.0, X[:, 3], np.floor(X[:, 4] + 0.5))
    return np.stack([1 - succ * s, lat + t, b, loss], 1)


# ------------------------------------------------------------ dominance tools
def nd_sort(F):
    """Fast non-dominated sorting (Deb et al. 2002); returns the rank of every row."""
    le = (F[:, None, :] <= F[None, :, :]).all(-1)
    lt = (F[:, None, :] < F[None, :, :]).any(-1)
    dom = le & lt                       # dom[i, j]: i dominates j
    count = dom.sum(0).astype(int)
    rank = np.full(len(F), -1)
    r, cur = 0, np.where(count == 0)[0]
    while cur.size:
        rank[cur] = r
        count = count - dom[cur].sum(0)
        count[rank >= 0] = -1
        cur = np.where(count == 0)[0]
        r += 1
    return rank


def crowding(F, idx):
    d = np.zeros(len(idx))
    if len(idx) <= 2:
        d[:] = np.inf
        return d
    for m in range(F.shape[1]):
        o = np.argsort(F[idx, m], kind="stable")
        fm = F[idx[o], m]
        d[o[0]] = d[o[-1]] = np.inf
        span = fm[-1] - fm[0]
        if span > 0:
            d[o[1:-1]] += (fm[2:] - fm[:-2]) / span
    return d


def nondominated(F, chunk=300):
    """Boolean mask of the non-dominated rows of a large set (chunked brute force)."""
    keep = np.ones(len(F), bool)
    for s in range(0, len(F), chunk):
        blk = F[s:s + chunk]
        dom = ((F[None, :, :] <= blk[:, None, :]).all(-1) & (F[None, :, :] < blk[:, None, :]).any(-1)).any(1)
        keep[s:s + chunk] = ~dom
    return keep


def hv2d(P, ref):
    P = P[(P < ref).all(1)]
    if len(P) == 0:
        return 0.0
    P = P[np.argsort(P[:, 0], kind="stable")]
    stair, ymin = [], np.inf
    for x, y in P:
        if y < ymin:
            stair.append((x, y))
            ymin = y
    hv = 0.0
    for k, (x, y) in enumerate(stair):
        xn = stair[k + 1][0] if k + 1 < len(stair) else ref[0]
        hv += (xn - x) * (ref[1] - y)
    return hv


def hv3d(P, ref):
    """Exact 3-D hypervolume by slicing along the third objective."""
    P = P[(P < ref).all(1)]
    if len(P) == 0:
        return 0.0
    P = P[np.argsort(P[:, 2], kind="stable")]
    z = np.append(P[:, 2], ref[2])
    return float(sum((z[k + 1] - z[k]) * hv2d(P[:k + 1, :2], ref[:2]) for k in range(len(P)) if z[k + 1] > z[k]))


def igd(A, R):
    """Inverted generational distance of front A to reference front R (deck slide 18)."""
    return float(np.sqrt(((R[:, None, :] - A[None, :, :]) ** 2).sum(-1)).min(1).mean())


def cliffs_delta(a, b):
    a, b = np.asarray(a), np.asarray(b)
    return float(((a[:, None] > b[None, :]).sum() - (a[:, None] < b[None, :]).sum()) / (len(a) * len(b)))


# -------------------------------------------------------------------- NSGA-II
def _sbx(P, rng, lb, ub, pc, eta):
    C = P.copy()
    for i in range(0, len(P) - 1, 2):
        if rng.random() > pc:
            continue
        for j in range(P.shape[1]):
            if rng.random() > 0.5:
                continue
            x1, x2 = sorted((P[i, j], P[i + 1, j]))
            if x2 - x1 < 1e-12:
                continue
            u = rng.random()
            out = []
            for beta in (1 + 2 * (x1 - lb[j]) / (x2 - x1), 1 + 2 * (ub[j] - x2) / (x2 - x1)):
                alpha = 2 - beta ** -(eta + 1)
                bq = (u * alpha) ** (1 / (eta + 1)) if u <= 1 / alpha else (1 / (2 - u * alpha)) ** (1 / (eta + 1))
                out.append(bq)
            c1 = np.clip(0.5 * ((x1 + x2) - out[0] * (x2 - x1)), lb[j], ub[j])
            c2 = np.clip(0.5 * ((x1 + x2) + out[1] * (x2 - x1)), lb[j], ub[j])
            if rng.random() < 0.5:
                c1, c2 = c2, c1
            C[i, j], C[i + 1, j] = c1, c2
    return C


def _poly(X, rng, lb, ub, pm, eta):
    X = X.copy()
    for i in range(len(X)):
        for j in range(X.shape[1]):
            if rng.random() >= pm:
                continue
            x, lo, hi = X[i, j], lb[j], ub[j]
            u, mp = rng.random(), 1 / (eta + 1)
            if u < 0.5:
                dq = (2 * u + (1 - 2 * u) * (1 - (x - lo) / (hi - lo)) ** (eta + 1)) ** mp - 1
            else:
                dq = 1 - (2 * (1 - u) + 2 * (u - 0.5) * (1 - (hi - x) / (hi - lo)) ** (eta + 1)) ** mp
            X[i, j] = np.clip(x + dq * (hi - lo), lo, hi)
    return X


def nsga2(fobj, lb, ub, pop=80, gens=60, seed=0, pc=0.9, eta_c=15, pm=0.25, eta_m=20, hv_fn=None):
    """Deck slide 14 defaults: population 80, 60 generations (4,880 evaluations),
    SBX p=0.9 eta=15, polynomial mutation p=0.25 eta=20.  Returns final front and HV log."""
    rng = np.random.default_rng(seed)
    X = lb + rng.random((pop, len(lb))) * (ub - lb)
    F = fobj(X)
    hv_log = []
    for _ in range(gens):
        rank = nd_sort(F)
        cd = np.zeros(pop)
        for r in np.unique(rank):
            idx = np.where(rank == r)[0]
            cd[idx] = crowding(F, idx)
        a, b = rng.integers(0, pop, (2, pop))
        better = (rank[a] < rank[b]) | ((rank[a] == rank[b]) & (cd[a] > cd[b]))
        parents = np.where(better, a, b)
        kids = _poly(_sbx(X[parents], rng, lb, ub, pc, eta_c), rng, lb, ub, pm, eta_m)
        XX, FF = np.vstack([X, kids]), np.vstack([F, fobj(kids)])
        rank = nd_sort(FF)
        sel = []
        for r in range(rank.max() + 1):
            idx = np.where(rank == r)[0]
            if len(sel) + len(idx) <= pop:
                sel.extend(idx.tolist())
            else:
                d = crowding(FF, idx)
                sel.extend(idx[np.argsort(-d, kind="stable")][: pop - len(sel)].tolist())
                break
        X, F = XX[sel], FF[sel]
        if hv_fn is not None:
            hv_log.append(hv_fn(F[nd_sort(F) == 0]))
    front = nd_sort(F) == 0
    return X[front], F[front], hv_log


# ------------------------------------------------------------------------ PSO
DECK_WEIGHTS = {  # deck slide 15: (quality, latency, bandwidth, reliability)
    "default": (0.4, 0.2, 0.2, 0.2), "quality": (0.7, 0.1, 0.1, 0.1), "latency": (0.2, 0.5, 0.15, 0.15),
    "bandwidth": (0.2, 0.15, 0.5, 0.15), "reliability": (0.2, 0.15, 0.15, 0.5)}


def image_side_weights(w):
    """Map a deck weight vector to the image-side objectives (quality, bpp, processing time):
    the latency weight goes to processing time; the reliability term needs the network."""
    w1, w2, w3, _ = w
    v = np.array([w1, w3, w2], float)
    return v / v.sum()


def pso_weighted(fobj, lb, ub, w_vec, swarm=20, iters=48, seed=0, c1=1.5, c2=1.5, inertia=0.7):
    """Deck slide 15 budget-matched PSO: swarm 20 x 48 iterations = 960 evaluations per weight vector."""
    rng = np.random.default_rng(seed)
    X = lb + rng.random((swarm, len(lb))) * (ub - lb)
    V = np.zeros_like(X)
    F = fobj(X) @ w_vec
    P, PF = X.copy(), F.copy()
    g = P[np.argmin(PF)].copy()
    for _ in range(iters - 1):
        r1, r2 = rng.random(X.shape), rng.random(X.shape)
        V = inertia * V + c1 * r1 * (P - X) + c2 * r2 * (g - X)
        X = np.clip(X + V, lb, ub)
        F = fobj(X) @ w_vec
        imp = F < PF
        P[imp], PF[imp] = X[imp], F[imp]
        g = P[np.argmin(PF)].copy()
    return g


def exhaustive(sur):
    """Every setting the optimiser can choose: 86 q x 91 r x 3 enhancers = 23,478 points."""
    q = np.arange(10, 96, dtype=float)
    r = np.round(np.arange(10, 101) / 100.0, 2)
    Q, R, E = np.meshgrid(q, r, np.arange(3), indexing="ij")
    q, r, e = Q.ravel(), R.ravel(), E.ravel().astype(int)
    s, b, t = sur(q, r, e)
    return normalise(s, b, t), dict(q=q, r=r, e=e, ssim=s, bpp=b, ms=t)


def front_2d(bpp, ssim):
    """Indices of the SSIM-vs-bpp Pareto front, sorted by bpp."""
    o = np.lexsort((-ssim, bpp))
    keep, best = [], -np.inf
    for i in o:
        if ssim[i] > best:
            keep.append(i)
            best = ssim[i]
    return np.array(keep)


def bpp_at(front_bpp, front_ssim, s):
    """Cheapest bpp reaching SSIM s on a front (log-linear between front points)."""
    if s > front_ssim[-1] or s < front_ssim[0]:
        return None
    k = np.searchsorted(front_ssim, s)
    if k == 0:
        return float(front_bpp[0])
    s0, s1, b0, b1 = front_ssim[k - 1], front_ssim[k], front_bpp[k - 1], front_bpp[k]
    t = (s - s0) / (s1 - s0) if s1 > s0 else 0.0
    return float(np.exp(np.log(b0) + t * (np.log(b1) - np.log(b0))))


# =====================================================================================
# Audited optimisers (research-upgrade plan, Section 2A).  The functions above are kept
# unchanged so the earlier results reproduce; the comparison script uses the ones below.
# =====================================================================================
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
