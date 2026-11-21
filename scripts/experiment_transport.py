"""Transport experiment (hypothesis H6): selective-repeat ARQ against the team's stop-and-wait transfer.

For four file sizes on every network, 100 seeds each:
    legacy       the team's protocol through --legacy=1 (window 1, fixed 500 ms timeout, abort on failure)
    w = 1        the new protocol with one packet in flight (adaptive timeout, selective acknowledgements)
    w = 4/16/64  the new protocol with a sliding window
All use 1,024-byte payloads and 3 retries, so delivery probability is comparable.  A second part repeats the
largest window on the Moderate and Congested links with each queue discipline.

    python scripts/experiment_transport.py         # about 2 minutes
Writes outputs/transport/transport.json and transport.csv."""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from smartqos_dl import config as C, netsim as N  # noqa: E402

SIZES = (10_000, 30_000, 100_000, 300_000)
RUNS, PAYLOAD, RETRIES = 100, 1024, 3
CONFIGS = [("legacy stop-and-wait", dict(window=1, legacy=True)), ("w = 1", dict(window=1)), ("w = 4", dict(window=4)),
           ("w = 16", dict(window=16)), ("w = 64", dict(window=64))]


def run(net, size, window, legacy=False):
    rows = [(size, PAYLOAD, window, RETRIES, k) for k in range(1, RUNS + 1)]
    df = N.sweep(net, rows, legacy=legacy, timeout_ms=500.0)
    ok = df["complete"].to_numpy().astype(bool)
    end = np.where(ok, df["rx_complete_ms"], df["sender_ms"])
    rate = N.network(net)["rateMbps"] * 1e6
    done = end[ok]
    return dict(delivered=float(ok.mean()), t50_ms=float(np.median(done)) if ok.any() else None,
                t95_ms=float(np.percentile(done, 95)) if ok.any() else None,
                link_use=float(np.mean(size * 8 / (done / 1000.0) / rate)) if ok.any() else None,
                wire_overhead=float(df["wire_bytes"].mean() / size - 1.0),
                transmissions_per_packet=float((df["transmissions"] / df["total"]).mean()))


def main():
    rows = []
    for name in N.networks():
        for size in SIZES:
            for label, cfg in CONFIGS:
                r = run(name, size, cfg["window"], cfg.get("legacy", False))
                rows.append(dict(network=name, bytes=size, protocol=label, **r))
            base = rows[-len(CONFIGS)]
            fair = [x for x in rows[-len(CONFIGS) + 1:] if x["delivered"] >= base["delivered"] - 0.02]
            best = min(fair, key=lambda x: x["t95_ms"] or 1e18)
            print(f"{name:10s} {size // 1000:4d} kB: stop-and-wait t95 {base['t95_ms']:9.0f} ms (delivered {base['delivered']:.2f}) | "
                  f"best window {best['protocol']:7s} t95 {best['t95_ms']:8.0f} ms (delivered {best['delivered']:.2f}), "
                  f"{base['t95_ms'] / best['t95_ms']:.1f}x faster", flush=True)
    df = pd.DataFrame(rows)
    qd = []
    for name in ("moderate", "congested"):
        for q in ("fqcodel", "codel", "fifo"):
            net = dict(N.network(name), qdisc=q)
            for size in (100_000, 300_000):
                qd.append(dict(network=name, qdisc=q, bytes=size, **run(net, size, 64)))
    out = C.OUT / "transport"
    out.mkdir(parents=True, exist_ok=True)
    df.to_csv(out / "transport.csv", index=False)
    # H6: on Moderate and Poor, does the best window at least halve the 95th-percentile time at equal delivery?
    h6 = {}
    for name in ("moderate", "poor"):
        ratios = []
        for size in SIZES:
            d = df[(df.network == name) & (df.bytes == size)]
            base = d[d.protocol == "legacy stop-and-wait"].iloc[0]
            cand = d[(d.protocol != "legacy stop-and-wait") & (d.delivered >= base.delivered - 0.02)]
            ratios.append(float(base.t95_ms / cand.t95_ms.min()))
        h6[name] = dict(speedup_by_size=dict(zip(map(str, SIZES), ratios)), min_speedup=min(ratios), holds=min(ratios) >= 2.0)
    json.dump(dict(runs=RUNS, payload=PAYLOAD, retries=RETRIES, h6=h6, queue_discs=qd,
                   table=df.to_dict(orient="records")), open(out / "transport.json", "w"), indent=1)
    print("H6:", json.dumps(h6))


if __name__ == "__main__":
    main()
