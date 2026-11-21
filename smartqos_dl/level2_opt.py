"""Optimisers for the Level-2 problem, all on the same discrete space and the same evaluator:

    run_sobol        scrambled Sobol sampling
    run_nsga2        the project's existing NSGA-II (real-coded SBX and polynomial mutation, floor decoding)
    run_nsga2_int    NSGA-II with integer genes: uniform crossover, step mutation for ordered variables and
                     reset mutation for categorical ones, no repeated settings
    run_bo           Bayesian optimisation: mixed-variable Gaussian process, constrained qLogNEHVI (or
                     qLogNParEGO) over a discrete candidate set, optional warm start from the Level-1 front

Every run returns the list of settings it evaluated, in order (index vectors); scores come from the evaluator.
"""
from __future__ import annotations

import time
import warnings

import numpy as np
from scipy.stats import qmc

from . import level2 as L2, optimize as O, pareto as PF

D = len(L2.SPACE)


def _random(rng, n):
    return np.stack([rng.integers(0, s, n) for s in L2.SIZES], 1)


def _fronts(F):
    """Non-dominated fronts as index arrays, best first (optimize.nd_sort returns one rank per row)."""
    rank = O.nd_sort(F)
    return [np.where(rank == r)[0] for r in range(rank.max() + 1)]


def run_sobol(ev, budget, seed):
    U = qmc.Sobol(D, seed=seed).random(budget)
    X = np.minimum((U * L2.SIZES).astype(int), L2.SIZES - 1)
    for x in X:
        ev.objective(x)
    return [L2.canonical(x) for x in X]


def run_nsga2(ev, budget, seed, pop=10):
    """The existing implementation, unchanged: every variable real-coded in [0, size), decoded by floor."""
    hist = []

    def fobj(X):
        idx = np.clip(np.floor(X).astype(int), 0, L2.SIZES - 1)
        hist.extend(L2.canonical(x) for x in idx)
        return np.stack([ev.objective(x) for x in idx])
    O.nsga2(fobj, np.zeros(D), L2.SIZES - 1e-6, pop=pop, gens=budget // pop - 1, seed=seed)
    return hist[:budget]


def run_nsga2_int(ev, budget, seed, pop=10, init=None):
    rng = np.random.default_rng(seed)
    seen = {}

    def score(x):
        k = L2.canonical(x)
        if k not in seen:
            seen[k] = ev.objective(np.array(k))
        return seen[k]

    def fresh(x):
        """Mutate until the setting is new (bounded tries)."""
        for _ in range(50):
            if L2.canonical(x) not in seen:
                return x
            x = mutate(x.copy(), force=True)
        return _random(rng, 1)[0]

    def mutate(x, force=False):
        hit = rng.random(D) < 1.0 / D
        if force and not hit.any():
            hit[rng.integers(0, D)] = True
        for d in np.where(hit)[0]:
            if L2.SPACE[d][2] == "cat":
                x[d] = rng.integers(0, L2.SIZES[d])
            else:
                x[d] = int(np.clip(x[d] + rng.choice([-2, -1, 1, 2]), 0, L2.SIZES[d] - 1))
        return x
    P_ = _random(rng, pop)
    if init is not None:
        P_[:min(pop, len(init))] = np.asarray(init)[:pop]
    hist = []
    P_ = np.stack([fresh(x) for x in P_])
    F = np.stack([score(x) for x in P_])
    hist += [L2.canonical(x) for x in P_]
    while len(hist) < budget:
        fronts = _fronts(F)
        rank = np.empty(len(P_), int)
        crowd = np.empty(len(P_))
        for r, fr in enumerate(fronts):
            rank[fr] = r
            crowd[fr] = O.crowding(F, fr)
        kids = []
        while len(kids) < pop:
            a, b = rng.integers(0, len(P_), 2), rng.integers(0, len(P_), 2)
            pa = a[0] if (rank[a[0]], -crowd[a[0]]) <= (rank[a[1]], -crowd[a[1]]) else a[1]
            pb = b[0] if (rank[b[0]], -crowd[b[0]]) <= (rank[b[1]], -crowd[b[1]]) else b[1]
            child = np.where(rng.random(D) < 0.5, P_[pa], P_[pb])
            child = fresh(mutate(child.copy()))
            if not any((child == k).all() for k in kids):       # no twins inside one generation
                kids.append(child)
        kids = np.stack(kids)[:max(0, budget - len(hist))]
        if len(kids) == 0:
            break
        Fk = np.stack([score(x) for x in kids])
        hist += [L2.canonical(x) for x in kids]
        P2, F2 = np.vstack([P_, kids]), np.vstack([F, Fk])
        keep = []
        for fr in _fronts(F2):
            if len(keep) + len(fr) <= pop:
                keep += list(fr)
            else:
                cd = O.crowding(F2, fr)
                keep += [fr[j] for j in np.argsort(-cd)[:pop - len(keep)]]
                break
        P_, F = P2[keep], F2[keep]
    return hist[:budget]


# -------------------------------------------------------------------------------------- Bayesian
def _neighbours(points, rng, cap):
    out = []
    for x in points:
        for d in range(D):
            steps = range(L2.SIZES[d]) if L2.SPACE[d][2] == "cat" else (x[d] - 2, x[d] - 1, x[d] + 1, x[d] + 2)
            for v in steps:
                if 0 <= v < L2.SIZES[d] and v != x[d]:
                    y = np.array(x)
                    y[d] = v
                    out.append(y)
    if len(out) > cap:
        out = [out[i] for i in rng.choice(len(out), cap, replace=False)]
    return out


def run_bo(ev, budget, seed, init=None, n_init=20, batch=5, acq_name="qlognehvi", n_random=1, n_cand=768,
           log=None):
    """init: optional list of index vectors evaluated first (warm start); the rest of the n_init points are Sobol.
    Each batch holds batch - n_random acquisition picks and n_random uniformly random settings."""
    import torch
    from botorch.acquisition.multi_objective.logei import qLogNoisyExpectedHypervolumeImprovement
    from botorch.acquisition.multi_objective.objective import IdentityMCMultiOutputObjective
    from botorch.acquisition.multi_objective.parego import qLogNParEGO
    from botorch.fit import fit_gpytorch_mll
    from botorch.models import MixedSingleTaskGP
    from botorch.models.transforms.outcome import Standardize
    from botorch.optim.optimize import optimize_acqf_discrete
    from botorch.sampling.normal import SobolQMCNormalSampler
    from gpytorch.mlls import ExactMarginalLogLikelihood
    warnings.filterwarnings("ignore")
    torch.manual_seed(seed)
    torch.set_default_dtype(torch.double)
    rng = np.random.default_rng(seed)
    scale = np.where(np.isin(np.arange(D), L2.CAT_DIMS), 1.0, np.maximum(L2.SIZES - 1, 1))

    def unit(X):
        return torch.tensor(np.asarray(X, float) / scale)
    hist, rows = [], {}

    def observe(x):
        k = L2.canonical(x)
        hist.append(k)
        if k not in rows:
            r = ev.evaluate(L2.to_setting(k))
            f = r["f"]
            rows[k] = [-f[0], -np.log(f[1]), -np.log(f[2]), L2.MIN_DECODABLE - r["decodable"]]
    start = [np.asarray(x) for x in (init or [])][:n_init]
    U = qmc.Sobol(D, seed=seed).random(n_init)
    sob = np.minimum((U * L2.SIZES).astype(int), L2.SIZES - 1)
    for x in start + [x for x in sob][:n_init - len(start)]:
        observe(x)
    t_model = []
    while len(hist) < budget:
        t0 = time.time()
        keys = list(rows)
        X = unit(keys)
        Y = torch.tensor(np.array([rows[k] for k in keys]))
        model = MixedSingleTaskGP(X, Y, cat_dims=L2.CAT_DIMS, outcome_transform=Standardize(m=Y.shape[1]))
        fit_gpytorch_mll(ExactMarginalLogLikelihood(model.likelihood, model))
        feas = Y[:, 3] <= 0
        Yf = Y[feas][:, :3] if feas.any() else Y[:, :3]
        ref = Yf.min(0).values - 0.1 * (Yf.max(0).values - Yf.min(0).values + 1e-9)
        Fraw = np.array([[-rows[k][0], np.exp(-rows[k][1]), np.exp(-rows[k][2])] for k in keys])
        ok = np.array([rows[k][3] <= 0 for k in keys])
        par = [keys[i] for i in np.where(ok)[0][PF.nondominated3(Fraw[ok])]] if ok.any() else keys[:5]
        cand = [x for x in _random(rng, n_cand // 2)] + _neighbours(par, rng, n_cand // 2)
        cand = list({L2.canonical(x): None for x in cand if L2.canonical(x) not in rows})
        k_acq = min(batch - n_random, budget - len(hist))
        picks = []
        if k_acq > 0 and len(cand) > k_acq:
            sampler = SobolQMCNormalSampler(torch.Size([64]))
            cons = [lambda Z: Z[..., 3]]
            if acq_name == "qlognehvi":
                acq = qLogNoisyExpectedHypervolumeImprovement(
                    model, ref_point=ref.tolist(), X_baseline=X, sampler=sampler, prune_baseline=True,
                    objective=IdentityMCMultiOutputObjective(outcomes=[0, 1, 2]), constraints=cons)
            else:
                acq = qLogNParEGO(model, X_baseline=X, sampler=sampler, prune_baseline=True,
                                  objective=IdentityMCMultiOutputObjective(outcomes=[0, 1, 2]), constraints=cons)
            best, _ = optimize_acqf_discrete(acq, q=k_acq, choices=unit(cand), max_batch_size=256, unique=True)
            picks = [tuple(int(v) for v in np.rint(b.numpy() * scale)) for b in best]
        t_model.append(time.time() - t0)
        extra = [x for x in cand if x not in picks]
        n_rand = min(budget - len(hist) - len(picks), max(n_random, batch - len(picks)))
        if n_rand > 0 and extra:
            picks += [extra[i] for i in rng.choice(len(extra), min(n_rand, len(extra)), replace=False)]
        for x in picks:
            observe(np.array(x))
        if log:
            log(f"    {len(hist)} evaluations, model+acquisition {t_model[-1]:.1f} s")
    return hist[:budget], float(np.mean(t_model)) if t_model else 0.0
