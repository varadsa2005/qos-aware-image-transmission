"""Small statistics helpers shared by the experiment scripts (research plan, Section 8)."""
from __future__ import annotations

import numpy as np
from scipy import stats


def bootstrap_ci(x, n: int = 10000, seed: int = 0, level: float = 0.95) -> tuple[float, float]:
    """Percentile bootstrap interval of the mean."""
    x = np.asarray(x, float)
    if len(x) < 2:
        return float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    means = x[rng.integers(0, len(x), (n, len(x)))].mean(1)
    a = (1 - level) / 2
    return float(np.quantile(means, a)), float(np.quantile(means, 1 - a))


def holm(pvals) -> list[float]:
    p = np.asarray(pvals, float)
    order, adj, run = np.argsort(p), np.empty(len(p)), 0.0
    for k, i in enumerate(order):
        run = max(run, min(1.0, (len(p) - k) * p[i]))
        adj[i] = run
    return [float(v) for v in adj]


def paired(a, b, seed: int = 0) -> dict:
    """a against b on the same items: mean difference with a bootstrap interval, Wilcoxon signed-rank p (two-sided),
    share of items where a is worse."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    d = a - b
    lo, hi = bootstrap_ci(d, seed=seed)
    p = float(stats.wilcoxon(d).pvalue) if np.any(d != 0) else 1.0
    return dict(n=int(len(d)), mean_a=float(a.mean()), mean_b=float(b.mean()), diff=float(d.mean()), ci95=[lo, hi],
                wilcoxon_p=p, worse_share=float((d < 0).mean()))


def a12(x, y) -> float:
    """Vargha-Delaney effect size: probability that a value of x exceeds one of y (ties count half)."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    return float(((x[:, None] > y[None, :]).sum() + 0.5 * (x[:, None] == y[None, :]).sum()) / (len(x) * len(y)))


def mann_whitney(x, y) -> float:
    return float(stats.mannwhitneyu(x, y, alternative="two-sided").pvalue)
