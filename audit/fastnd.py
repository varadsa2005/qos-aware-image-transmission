"""O(n log n) non-dominated filter for 3 minimised objectives (sort by f1, prefix-minimum of f3 over f2 ranks)."""
import numpy as np

def nondominated3(F):
    F = np.asarray(F, float)
    order = np.lexsort((F[:, 2], F[:, 1], F[:, 0]))
    Fs = F[order]
    keep_sorted = np.ones(len(Fs), bool)
    same = np.r_[False, (Fs[1:] == Fs[:-1]).all(1)]       # exact duplicates: keep the first copy only
    keep_sorted[same] = False
    ranks = np.searchsorted(np.unique(Fs[:, 1]), Fs[:, 1]) + 1
    n = ranks.max()
    tree = np.full(n + 1, np.inf)
    for i in np.where(keep_sorted)[0]:
        k, f3, best = ranks[i], Fs[i, 2], np.inf
        j = k
        while j > 0:
            if tree[j] < best: best = tree[j]
            j -= j & -j
        if best <= f3:
            keep_sorted[i] = False
            continue
        j = k
        while j <= n:
            if f3 < tree[j]: tree[j] = f3
            j += j & -j
    mask = np.zeros(len(F), bool)
    mask[order[keep_sorted]] = True
    return mask
