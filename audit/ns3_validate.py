"""Checks the analytic stop-and-wait model (sw_model.py) against the team's NS-3 program: 12 configurations
x 200 runs, plus 1,400 more runs of the worst case (Poor, 40 kB, 1,024 B, 1 retry).
Writes results/sw_model_validation.json.  Uses all cores; about 2-4 minutes."""
import json
import os
import re
import subprocess
import tempfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import _paths
from sw_model import transfer_stats

BIN = _paths.ns3_binary()
TMP = Path(tempfile.mkdtemp())
CONFIGS = [(sc, kb, p, t) for sc in ("good", "moderate", "poor")
           for kb, p, t in ((6, 1024, 1), (40, 1024, 1), (40, 512, 3), (120, 1200, 0))]


def one(args):
    sc, kb, p, t, run = args
    inp = TMP / f"in_{kb}.bin"
    out = TMP / f"rx_{os.getpid()}.bin"
    r = subprocess.run([str(BIN), f"--input={inp}", f"--output={out}", f"--scenario={sc}", f"--payload={p}",
                        f"--retries={t}", "--timeoutMs=500", "--seed=1", f"--run={run}"],
                       cwd=_paths.NS3_DIR, capture_output=True, text=True, timeout=900)
    ok = re.search(r"Transfer completed:\s*(YES|NO)", r.stdout).group(1) == "YES"
    dur = float(re.search(r"Transfer duration:\s*([\d.]+)", r.stdout).group(1))
    return ok, dur


def batch(sc, kb, p, t, runs):
    with ProcessPoolExecutor() as ex:
        res = list(ex.map(one, [(sc, kb, p, t, k) for k in runs]))
    ok = np.array([a for a, _ in res])
    durs = np.array([d for a, d in res if a])
    return ok, durs


for kb in (6, 40, 120):
    pattern = bytes(range(256))
    (TMP / f"in_{kb}.bin").write_bytes((pattern * (kb * 1000 // 256 + 1))[:kb * 1000])
rows = []
for sc, kb, p, t in CONFIGS:
    ok, durs = batch(sc, kb, p, t, range(1, 201))
    pm, dm, _ = transfer_stats(kb * 1000, p, t, sc)
    rows.append(dict(scenario=sc, kb=kb, payload=p, retries=t, runs=200, p_ns3=float(ok.mean()), p_model=float(pm),
                     p_se=float(ok.std() / np.sqrt(len(ok))), dur_ns3=(float(durs.mean()) if len(durs) else None),
                     dur_model=float(dm)))
    print(rows[-1], flush=True)
ok, _ = batch("poor", 40, 1024, 1, range(201, 1601))
first = [r for r in rows if (r["scenario"], r["kb"], r["payload"], r["retries"]) == ("poor", 40, 1024, 1)][0]
p_all = (first["p_ns3"] * 200 + ok.sum()) / (200 + len(ok))
out = dict(configs=rows, worst_case_pooled=dict(scenario="poor", kb=40, payload=1024, retries=1, runs=200 + len(ok),
                                               p_ns3=float(p_all), p_model=first["p_model"],
                                               p_se=float(np.sqrt(p_all * (1 - p_all) / (200 + len(ok))))),
           max_abs_duration_error_pct=max(abs(r["dur_model"] - r["dur_ns3"]) / r["dur_ns3"] * 100 for r in rows if r["dur_ns3"]))
json.dump(out, open(_paths.RESULTS / "sw_model_validation.json", "w"), indent=1)
print(json.dumps(out["worst_case_pooled"]), "max duration error %.2f%%" % out["max_abs_duration_error_pct"])
