"""Unit tests for the optimisation tools (hypervolume, dominance, NSGA-II on a known problem)."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from smartqos_dl import optimize as O  # noqa: E402


def test_hypervolume_known_values():
    assert abs(O.hv2d(np.array([[0.2, 0.8], [0.8, 0.2]]), np.ones(2)) - 0.28) < 1e-12
    assert abs(O.hv3d(np.array([[0.5, 0.5, 0.5], [0.25, 0.75, 0.75]]), np.ones(3)) - 0.140625) < 1e-12


def test_dominance():
    F = np.array([[1, 2], [2, 1], [2, 2], [3, 3]], float)
    assert O.nd_sort(F).tolist() == [0, 0, 1, 2]
    assert O.nondominated(F).tolist() == [True, True, False, False]


def test_nsga2_finds_known_front():
    # Schaffer-type problem: f1 = x^2, f2 = (x-2)^2; Pareto set x in [0, 2]
    f = lambda X: np.stack([X[:, 0] ** 2, (X[:, 0] - 2) ** 2], 1)  # noqa: E731
    X, F, _ = O.nsga2(f, np.array([-5.0]), np.array([5.0]), pop=40, gens=40, seed=1)
    assert (X[:, 0] > -0.05).all() and (X[:, 0] < 2.05).all() and len(X) >= 20


if __name__ == "__main__":
    for n, fn in list(globals().items()):
        if n.startswith("test_"):
            fn(); print("ok", n)
