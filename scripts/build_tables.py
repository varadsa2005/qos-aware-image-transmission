"""Build the NS-3 transfer tables (Level 1).  One table per network in configs/networks.json:
18 file sizes x 3 payloads x 9 windows x 4 retry limits x 24 seeds = 46,656 transfers each.

    python scripts/build_tables.py                 # all networks (about 20 minutes on 2 cores)
    python scripts/build_tables.py poor unstable   # selected networks
"""
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from smartqos_dl import netsim as N, tables as T  # noqa: E402

if __name__ == "__main__":
    names = sys.argv[1:] or list(N.networks())
    t0 = time.time()
    for name in names:
        T.build(name)
    print(f"done: {len(names)} tables in {time.time() - t0:.0f} s")
