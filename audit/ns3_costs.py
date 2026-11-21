"""Wall-clock cost of one NS-3 transfer: the built binary called directly versus ./ns3 run (which the bridge
and adapter use).  Good link, payload 1,024 B, 3 retries.  Writes results/ns3_costs.json."""
import json
import subprocess
import tempfile
import time
from pathlib import Path

import _paths

BIN = _paths.ns3_binary()
SIZES = [10_000, 50_000, 200_000, 800_000]


def blob(path, n):
    pattern = bytes(range(256))
    path.write_bytes((pattern * (n // 256 + 1))[:n])


def run_binary(inp, out, seed_run):
    t0 = time.perf_counter()
    r = subprocess.run([str(BIN), f"--input={inp}", f"--output={out}", "--scenario=good", "--payload=1024",
                        "--retries=3", "--timeoutMs=500", "--seed=1", f"--run={seed_run}"],
                       cwd=_paths.NS3_DIR, capture_output=True, text=True, timeout=600)
    assert "Transfer completed" in r.stdout, r.stdout + r.stderr
    return (time.perf_counter() - t0) * 1000


with tempfile.TemporaryDirectory() as td:
    td = Path(td)
    out = {"binary": BIN.name, "per_size_ms": {}}
    for n in SIZES:
        inp = td / f"in_{n}.bin"
        blob(inp, n)
        ts = [run_binary(inp, td / "rx.bin", k) for k in range(1, 6)]
        out["per_size_ms"][str(n)] = round(sum(ts) / len(ts), 1)
        print(n, "bytes:", out["per_size_ms"][str(n)], "ms per transfer", flush=True)
    out["mean_binary_ms"] = round(sum(out["per_size_ms"].values()) / len(SIZES), 1)
    inp = td / "in_50000.bin"
    ts = []
    for k in range(1, 4):
        t0 = time.perf_counter()
        subprocess.run([str(_paths.NS3_DIR / "ns3"), "run",
                        f"scratch/qos-image-transfer-real --input={inp} --output={td / 'rx.bin'} --scenario=good "
                        f"--payload=1024 --retries=3 --timeoutMs=500 --seed=1 --run={k}"],
                       cwd=_paths.NS3_DIR, capture_output=True, text=True, timeout=600, check=True)
        ts.append((time.perf_counter() - t0) * 1000)
    out["ns3_run_ms_50kB"] = round(sum(ts) / len(ts), 1)
    out["ratio"] = round(out["ns3_run_ms_50kB"] / out["per_size_ms"]["50000"], 1)
json.dump(out, open(_paths.RESULTS / "ns3_costs.json", "w"), indent=1)
print(json.dumps(out, indent=1))
