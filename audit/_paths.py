"""Shared paths for the audit scripts.  Put this audit/ folder in the project root (next to smartqos_dl/).
NS-3 scripts need NS3_DIR (default ~/Documents/ns3-work/ns-3-dev, as in ns3_bridge.py) with the team's
program already built:  cd $NS3_DIR && ./ns3 build qos-image-transfer-real"""
import os
import sys
from pathlib import Path

AUDIT = Path(__file__).resolve().parent
ROOT = AUDIT.parent
RESULTS = AUDIT / "results"
RESULTS.mkdir(exist_ok=True)
for p in (str(ROOT), str(AUDIT)):
    if p not in sys.path:
        sys.path.insert(0, p)
NS3_DIR = Path(os.environ.get("NS3_DIR", Path.home() / "Documents/ns3-work/ns-3-dev"))
CACHE = ROOT / "outputs" / "opt" / "cache_opt.npz"


def ns3_binary(name="qos-image-transfer-real"):
    """The built program, e.g. build/scratch/ns3.49-qos-image-transfer-real-optimized (any version or profile)."""
    found = sorted((NS3_DIR / "build" / "scratch").glob(f"ns3*-{name}-*"))
    if not found:
        raise FileNotFoundError(f"No built {name} in {NS3_DIR}/build/scratch. Build it:  cd {NS3_DIR} && "
                                f"./ns3 build {name}   (set NS3_DIR if NS-3 lives elsewhere)")
    return found[0]


def need_cache():
    if not CACHE.exists():
        raise FileNotFoundError(f"{CACHE} not found: build the image-side cache first (python scripts/run_optimization.py)")
    return CACHE
