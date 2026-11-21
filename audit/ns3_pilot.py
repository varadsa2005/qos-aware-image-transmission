"""Reproduces the team's adaptive pilot (README: 793.23, 1,774.06 and 2,009.86 ms) with the built NS-3 program and
adds the stop-and-wait figures quoted in the plan (Section 2D): goodput and link use of the pilot, an 800 kB image
on Poor from the closed-form model, and the round trip on Poor with 16 packets queued.
Writes results/ns3_pilot.json."""
import json
import re
import subprocess
import tempfile
from pathlib import Path

import _paths
from smartqos_dl import pipeline as P
from sw_model import transfer_stats, LINKS, OVH

BIN = _paths.ns3_binary()
CTRL = {"good": (90, 1.0, 301, 793.23), "moderate": (70, 0.75, 302, 1774.06), "poor": (45, 0.5, 303, 2009.86)}
original = P.load_rgb(_paths.ROOT / "controlled_experiment.jpg")
out = {"pilot": {}}
with tempfile.TemporaryDirectory() as td:
    for sc, (q, r, run, readme_ms) in CTRL.items():
        data, _ = P.transmit(original, q, r)
        inp, rx = Path(td) / f"{sc}.jpg", Path(td) / f"rx_{sc}.jpg"
        inp.write_bytes(data)
        res = subprocess.run([str(BIN), f"--input={inp}", f"--output={rx}", f"--scenario={sc}", "--payload=1033",
                              "--retries=1", "--timeoutMs=500", "--seed=35791", f"--run={run}"],
                             cwd=_paths.NS3_DIR, capture_output=True, text=True, timeout=600)
        dur = float(re.search(r"Transfer duration:\s*([\d.]+)", res.stdout).group(1))
        retx = int(re.search(r"Retransmissions:\s*(\d+)", res.stdout).group(1))
        rate = LINKS[sc][0]
        goodput = len(data) * 8 / (dur / 1000)
        out["pilot"][sc] = dict(q=q, r=r, bytes=len(data), duration_ms=dur, readme_ms=readme_ms, retransmissions=retx,
                                goodput_mbps=round(goodput / 1e6, 3), link_use_pct=round(100 * goodput / rate, 1))
        print(sc, out["pilot"][sc], flush=True)
p1, d1, _ = transfer_stats(800_000, 1033, 1, "poor")
p3, d3, _ = transfer_stats(800_000, 1033, 3, "poor")
n = -(-800_000 // 1033)
rate, delay, _ = LINKS["poor"]
ser = 8 * (1033 + OVH) / rate * 1000                       # one data packet on the Poor link, ms
base_rtt = 2 * delay + ser + 8 * OVH / rate * 1000         # data out, ACK back
out["analytic_poor_800kB"] = dict(success_prob_1_retry=float(p1), duration_s_3_retries=round(float(d3) / 1000, 1),
                                  success_prob_3_retries=round(float(p3), 4),
                                  windowed_floor_s=round(((800_000 + n * OVH) * 8 / rate + base_rtt / 1000), 2))
out["poor_rtt_ms"] = dict(base=round(base_rtt, 1), with_16_in_flight=round(base_rtt + 15 * ser, 1))
json.dump(out, open(_paths.RESULTS / "ns3_pilot.json", "w"), indent=1)
print(json.dumps({k: v for k, v in out.items() if k != "pilot"}, indent=1))
