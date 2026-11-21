"""Small-budget comparison on the exact image-side problem (q, r, enhancer; 23,478 settings, exhaustive front known).
Methods at the same budget: qLogNEHVI and qLogNParEGO (BoTorch, mixed GP), NSGA-II (original and mixed-variable
operators), MOPSO with archive, Sobol sampling.  Hypervolume of everything evaluated, normalised as in
compare_optimizers.py, recorded every 10 evaluations.  Usage: python audit/mobo_compare.py <method> <seed> <budget>
Methods: qlognehvi, qlognparego (need BoTorch: pip install botorch), nsga2, nsga2_mixed, mopso, sobol.
Appends one line per run to audit/results/mobo_runs.jsonl; run_mobo.sh runs the full study."""
import json, sys, time, warnings  # noqa: E401
import numpy as np
warnings.filterwarnings("ignore")
import _paths
import audited_optimizers as A
from smartqos_dl import optimize as O
from fastnd import nondominated3

sur = O.Surrogate(_paths.need_cache())
qg = np.arange(10, 96, dtype=float); rg = np.round(np.arange(10, 101) / 100.0, 2)
Q, R, E = np.meshgrid(qg, rg, np.arange(3), indexing="ij")
FX = A.raw_objectives(*sur(Q.ravel(), R.ravel(), E.ravel().astype(int)))
front = FX[nondominated3(FX)]; norm = A.Normaliser(front); REF = np.full(3, 1.1)
HV0 = O.hv3d(norm(front), REF)
hv = lambda F: O.hv3d(norm(F[nondominated3(F)]), REF) / HV0  # noqa: E731

def fraw(q, r, e):
    return A.raw_objectives(*sur(q, r, e))

def curve(F, step=10):
    return [hv(F[:k]) for k in range(step, len(F) + 1, step)]

def run_emo(method, seed, budget):
    calls = []
    def rec(X):
        Fx = fraw(*O.decode(X)); calls.append(Fx); return Fx
    if method == "nsga2":
        O.nsga2(rec, O.LB, O.UB, pop=10, gens=budget // 10 - 1, seed=seed)
    elif method == "nsga2_mixed":
        A.nsga2_mixed(rec, O.LB, O.UB, pop=10, gens=budget // 10 - 1, seed=seed)
    elif method == "mopso":
        A.mopso(rec, O.LB, O.UB, swarm=10, iters=budget // 10, seed=seed)
    elif method == "sobol":
        A.sobol_search(rec, O.LB, O.UB, budget, seed=seed)
    return np.vstack(calls)[:budget]

def run_bo(method, seed, budget, n_init=10, batch=5):
    import torch
    from botorch.models import MixedSingleTaskGP
    from botorch.models.transforms.outcome import Standardize
    from botorch.fit import fit_gpytorch_mll
    from gpytorch.mlls import ExactMarginalLogLikelihood
    from botorch.acquisition.multi_objective.logei import qLogNoisyExpectedHypervolumeImprovement
    from botorch.acquisition.multi_objective.parego import qLogNParEGO
    from botorch.optim.optimize import optimize_acqf_mixed
    from botorch.sampling.normal import SobolQMCNormalSampler
    from botorch.utils.multi_objective.hypervolume import infer_reference_point
    from botorch.utils.multi_objective.pareto import is_non_dominated
    torch.manual_seed(seed); torch.set_default_dtype(torch.double)
    def snap(Xn):                                      # unit box -> setting -> snapped unit box
        q = np.rint(10 + 85 * Xn[:, 0]); r = np.round(0.10 + 0.90 * Xn[:, 1], 2); e = np.rint(Xn[:, 2]).astype(int)
        return np.stack([(q - 10) / 85, (r - 0.10) / 0.90, e], 1), q, r, e
    rng = np.random.default_rng(seed)
    from scipy.stats import qmc
    X0 = qmc.Sobol(2, seed=seed).random(n_init)
    X0 = np.column_stack([X0, rng.integers(0, 3, n_init)])
    Xs, q, r, e = snap(X0); F = fraw(q, r, e)
    X_all, F_all, t_acq = Xs, F, []
    bounds = torch.tensor([[0.0, 0.0, 0.0], [1.0, 1.0, 2.0]])
    while len(F_all) < budget:
        t0 = time.time()
        tX = torch.tensor(X_all); tY = -torch.tensor(F_all)
        model = MixedSingleTaskGP(tX, tY, cat_dims=[2], outcome_transform=Standardize(m=3))
        fit_gpytorch_mll(ExactMarginalLogLikelihood(model.likelihood, model))
        ref = infer_reference_point(tY[is_non_dominated(tY)])
        sampler = SobolQMCNormalSampler(torch.Size([64]))
        if method == "qlognehvi":
            acq = qLogNoisyExpectedHypervolumeImprovement(model, ref_point=ref.tolist(), X_baseline=tX, prune_baseline=True, sampler=sampler)
        else:
            acq = qLogNParEGO(model, X_baseline=tX, sampler=sampler, prune_baseline=True)
        k = min(batch, budget - len(F_all))
        cand, _ = optimize_acqf_mixed(acq, bounds=bounds, q=k, num_restarts=4, raw_samples=64,
                                      fixed_features_list=[{2: 0.0}, {2: 1.0}, {2: 2.0}])
        Xn, q, r, e = snap(cand.detach().numpy())
        t_acq.append(time.time() - t0)
        X_all = np.vstack([X_all, Xn]); F_all = np.vstack([F_all, fraw(q, r, e)])
    return F_all[:budget], float(np.mean(t_acq))

if __name__ == "__main__":
    method, seed, budget = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
    t0 = time.time()
    if method in ("qlognehvi", "qlognparego"):
        F, t_it = run_bo(method, seed, budget)
    else:
        F, t_it = run_emo(method, seed, budget), None
    row = dict(method=method, seed=seed, budget=budget, curve=curve(F), wall_s=time.time() - t0, s_per_iteration=t_it,
               distinct=int(len(np.unique(np.round(F, 10), axis=0))))
    with open(_paths.RESULTS / "mobo_runs.jsonl", "a") as f:
        f.write(json.dumps(row) + "\n")
    print(method, seed, "final HV share %.4f" % row["curve"][-1], "wall %.0f s" % row["wall_s"], flush=True)
