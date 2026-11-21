import argparse
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from smartqos_dl import optimize as O
from smartqos_dl.optimize import Surrogate
from ns3_optimizer_adapter import network_function


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--scenario", default="good",
                        choices=["good", "moderate", "poor"])
    parser.add_argument("--pop", type=int, default=4)
    parser.add_argument("--gens", type=int, default=1)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    cache_path = ROOT / "outputs/opt/cache_opt.npz"
    if not cache_path.exists():
        raise FileNotFoundError(f"Optimizer cache not found: {cache_path}")

    print("Loading image surrogate...")
    sur = Surrogate(str(cache_path))

    # Five decision variables: JPEG quality, resize ratio,
    # enhancement, packet payload, and maximum retransmissions.
    lb = np.array([9.5, 0.10, 0.0, 256.0, 0.0])
    ub = np.array([95.499, 1.00, 2.999, 1200.0, 3.0])

    network = network_function(args.scenario)

    def objective(X):
        return O.evaluate_with_network(sur, X, network)

    print("\nStarting network-aware NSGA-II")
    print("Scenario:", args.scenario)
    print("Population:", args.pop)
    print("Generations:", args.gens)
    print("Decision variables: q, r, e, payload, retries")
    print("Each new candidate may launch an NS-3 simulation.\n")

    X, F, hv_log = O.nsga2(
        objective,
        lb,
        ub,
        pop=args.pop,
        gens=args.gens,
        seed=args.seed,
    )

    q, r, e = O.decode(X[:, :3])
    payload = np.rint(X[:, 3]).astype(int)
    retries = np.floor(X[:, 4] + 0.5).astype(int)

    output_dir = ROOT / "outputs/network_optimization"
    output_dir.mkdir(parents=True, exist_ok=True)

    output_file = output_dir / f"{args.scenario}_nsga2.npz"
    csv_file = output_dir / f"{args.scenario}_nsga2.csv"

    np.savez(
        output_file,
        X=X,
        F=F,
        q=q,
        r=r,
        enhancement=e,
        payload=payload,
        retries=retries,
        scenario=args.scenario,
    )

    table = np.column_stack([q, r, e, payload, retries, F])
    np.savetxt(
        csv_file,
        table,
        delimiter=",",
        header="q,r,enhancement,payload,retries,quality_loss,total_latency_ms,bpp,residual_loss",
        comments="",
        fmt="%.6f",
    )

    print("\n========== NSGA-II RESULTS ==========")
    print("Scenario:", args.scenario)
    print("Pareto solutions:", len(X))
    print("Saved:", output_file)
    print("Saved:", csv_file)

    for i in range(len(X)):
        print(
            f"\nSolution {i + 1}: "
            f"q={q[i]}, r={r[i]:.2f}, enhancement={e[i]}, "
            f"payload={payload[i]}, retries={retries[i]}"
        )
        print(
            f"  Quality loss={F[i, 0]:.5f}, "
            f"total latency={F[i, 1]:.3f} ms, "
            f"BPP={F[i, 2]:.5f}, "
            f"residual loss={F[i, 3]:.5f}"
        )

    print("\nNetwork-aware optimization completed.")


if __name__ == "__main__":
    main()
