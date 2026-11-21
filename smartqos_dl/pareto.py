"""Pareto-front tools for three minimised objectives: an O(n log n) non-dominated filter (used on fronts of
hundreds of thousands of points), ideal-nadir normalisation and hypervolume."""
from __future__ import annotations

import numpy as np

from .optimize import hv3d  # exact 3-D hypervolume by slicing (unchanged project code)


def nondominated3(F) -> np.ndarray:
    """Boolean mask of the non-dominated rows of F (n, 3), all objectives minimised.  Duplicates keep one row.
    Sweep in lexicographic order with a Fenwick tree over the rank of the second objective holding the smallest
    third objective seen so far."""
    F = np.asarray(F, float)
    order = np.lexsort((F[:, 2], F[:, 1], F[:, 0]))
    Fs = F[order]
    keep = np.ones(len(Fs), bool)
    keep[np.r_[False, (Fs[1:] == Fs[:-1]).all(1)]] = False
    ranks = np.searchsorted(np.unique(Fs[:, 1]), Fs[:, 1]) + 1
    n = int(ranks.max())
    tree = np.full(n + 1, np.inf)
    for i in np.where(keep)[0]:
        k, f3, best = ranks[i], Fs[i, 2], np.inf
        j = k
        while j > 0:
            if tree[j] < best:
                best = tree[j]
            j -= j & -j
        if best <= f3:
            keep[i] = False
            continue
        j = k
        while j <= n:
            if f3 < tree[j]:
                tree[j] = f3
            j += j & -j
    mask = np.zeros(len(F), bool)
    mask[order[keep]] = True
    return mask


class Normaliser:
    """Maps objectives to [0, 1] between the ideal and nadir points of a reference front."""

    def __init__(self, front):
        front = np.asarray(front, float)
        self.lo, self.hi = front.min(0), front.max(0)
        self.span = np.where(self.hi > self.lo, self.hi - self.lo, 1.0)

    def __call__(self, F):
        return (np.asarray(F, float) - self.lo) / self.span


REF = np.full(3, 1.1)


def hypervolume(F, norm: Normaliser) -> float:
    """Hypervolume of the non-dominated part of F in normalised space, reference point (1.1, 1.1, 1.1).
    Points beyond the reference point contribute nothing."""
    Fn = norm(F)
    Fn = Fn[(Fn < REF).all(1)]
    if len(Fn) == 0:
        return 0.0
    return float(hv3d(Fn[nondominated3(Fn)], REF))
