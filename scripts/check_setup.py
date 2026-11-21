"""Check that everything the system needs is in place, and say how to fix what is missing.

    python scripts/check_setup.py
Exit code 0 when the demo, the tests and the report can run."""
import importlib
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

problems, notes = [], []


def need(cond, ok_msg, fix):
    print(("  ok    " if cond else "  MISS  ") + ok_msg)
    if not cond:
        problems.append(fix)
    return cond


print(f"Python {sys.version.split()[0]} ({sys.executable})")
need(sys.version_info >= (3, 11), "Python 3.11 or newer", "install Python 3.12+ (uv python install 3.12)")
for mod, pip in (("numpy", "numpy"), ("scipy", "scipy"), ("cv2", "opencv-python"), ("PIL", "pillow"), ("skimage", "scikit-image"),
                 ("pandas", "pandas"), ("matplotlib", "matplotlib"), ("jax", "jax[cpu]"), ("pytest", "pytest")):
    try:
        importlib.import_module(mod)
        need(True, f"package {pip}", "")
    except Exception:
        need(False, f"package {pip}", "uv pip install -r requirements.txt")
try:
    importlib.import_module("botorch")
    print("  ok    optional botorch (Level-2 Bayesian optimisation)")
except Exception:
    print("  info  optional botorch missing: only needed for scripts/optimize_level2.py (uv pip install -r requirements-bo.txt)")

from smartqos_dl import config as C, netsim as N  # noqa: E402

print(f"NS-3 directory: {N.ns3_dir()}  (set NS3_DIR to change)")
try:
    b = N.binary()
    need(True, f"NS-3 program {b.name}", "")
except FileNotFoundError:
    need(False, "NS-3 program qos-image-arq", "make ns3   (copies scratch/qos-image-arq.cc into NS-3 and builds it; see README)")

print(f"Data directory: {C.DATA}")
need((C.DATA / "kodak").exists() and len(list((C.DATA / "kodak").glob("*.png"))) >= 24, "Kodak images",
     "python scripts/get_data.py kodak")
for d in ("bsds500", "coco128", "urban100"):
    need((C.DATA / d).exists(), f"image set {d}", "python scripts/get_more_data.py && python scripts/prepare_data.py")
need((C.OUT / "data" / "manifest_sandbox.csv").exists(), "image manifest and splits", "python scripts/prepare_data.py")

print(f"Outputs: {C.OUT}")
for rel, fix in (("tables/poor.npz", "python scripts/build_tables.py"), ("cache/image_cache_sandbox.npz", "python scripts/build_image_cache.py"),
                 ("policy/policy_table.json", "python scripts/optimize_level1.py"), ("level1/summary.json", "python scripts/optimize_level1.py"),
                 ("checkpoints/H_core.npz", "make dl-bank tune-hybrid (receiver CNN)"),
                 ("checkpoints/slicenet.npz", "python scripts/train_slicenet.py")):
    need((C.OUT / rel).exists(), f"outputs/{rel}", fix)

if problems:
    print("\nTo fix, in order:")
    for fix in dict.fromkeys(problems):
        print("  " + fix)
    sys.exit(1)
print("\nAll set: make demo-e2e, make test and make report will run.")
if os.cpu_count():
    print(f"{os.cpu_count()} CPU cores available for the long experiments.")
