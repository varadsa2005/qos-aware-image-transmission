"""Aggregate mobo_runs.jsonl: hypervolume share of the exact image-side front against evaluations (10..100),
evaluations needed to reach 95% (mean curve), wall-clock, and Holm-corrected Mann-Whitney tests with A12."""
import collections
import json

import _paths
import numpy as np
from scipy.stats import mannwhitneyu
rows = [json.loads(l) for l in open(_paths.RESULTS / "mobo_runs.jsonl")]
by = collections.defaultdict(list)
for r in rows:
    by[r["method"]].append(r)
NAMES = {"qlognehvi": "qLogNEHVI", "qlognparego": "qLogNParEGO", "nsga2": "NSGA-II, original operators",
         "nsga2_mixed": "NSGA-II, mixed variables", "mopso": "MOPSO, archive", "sobol": "Sobol sampling"}
def a12(x, y):
    x, y = np.asarray(x), np.asarray(y)
    return float(((x[:, None] > y[None, :]).sum() + 0.5 * (x[:, None] == y[None, :]).sum()) / (len(x) * len(y)))
out = {"methods": {}, "tests": {}}
evals = list(range(10, 101, 10))
for m, rs in by.items():
    C = np.array([r["curve"] for r in rs])
    mean = C.mean(0)
    med = np.median(C, 0)
    reach95 = next((e for e, v in zip(evals, mean) if v >= 0.95), None)
    reach95_med = next((e for e, v in zip(evals, med) if v >= 0.95), None)
    out["methods"][NAMES[m]] = dict(runs=len(rs), evals=evals, mean=[round(v, 4) for v in mean], median=[round(float(v), 4) for v in med], min=[round(v, 4) for v in C.min(0)],
                                    max=[round(v, 4) for v in C.max(0)], final_sd=round(float(C[:, -1].std(ddof=1)), 4) if len(rs) > 1 else None,
                                    evals_to_95pct_mean=reach95, evals_to_95pct_median=reach95_med, wall_s_mean=round(float(np.mean([r["wall_s"] for r in rs])), 1),
                                    s_per_batch_of_5=(round(float(np.mean([r["s_per_iteration"] for r in rs])), 1) if rs[0]["s_per_iteration"] else None),
                                    distinct_mean=float(np.mean([r["distinct"] for r in rs])))
for at, idx in (("30 evaluations", 2), ("100 evaluations", 9)):
    if "qlognehvi" not in by:
        break
    base = np.array([r["curve"][idx] for r in by["qlognehvi"]])
    ents, ps = [], []
    for m in ("nsga2", "nsga2_mixed", "mopso", "sobol", "qlognparego"):
        if m not in by:
            continue
        other = np.array([r["curve"][idx] for r in by[m]])
        p = float(mannwhitneyu(base, other, alternative="two-sided").pvalue)
        ps.append(p); ents.append(dict(vs=NAMES[m], median_qlognehvi=round(float(np.median(base)), 4), median_other=round(float(np.median(other)), 4),
                                       p=round(p, 4), a12=round(a12(base, other), 2)))
    order = np.argsort(ps); run = 0.0
    for k_, i in enumerate(order):
        run = max(run, min(1.0, (len(ps) - k_) * ps[i])); ents[i]["holm_p"] = round(run, 4)
    out["tests"][at] = ents
json.dump(out, open(_paths.RESULTS / "mobo_summary.json", "w"), indent=1)
for k_, v in out["methods"].items():
    print(f"{k_:30s} n={v['runs']:2d} @30 {v['mean'][2]:.4f} @50 {v['mean'][4]:.4f} @100 {v['mean'][-1]:.4f} med@30 {v['median'][2]:.4f} med@100 {v['median'][-1]:.4f} [{v['min'][-1]:.4f}, {v['max'][-1]:.4f}] to95 mean {v['evals_to_95pct_mean']} median {v['evals_to_95pct_median']} wall {v['wall_s_mean']} s/batch {v['s_per_batch_of_5']} distinct {v['distinct_mean']}")
print(json.dumps(out["tests"], indent=1))
