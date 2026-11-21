"""Check the transfer tables: do interpolated lookups predict transfers that were never simulated for the table?

For each network, 60 random combinations of a real file size from the image cache (not a grid size), payload,
window and retry limit are sent through NS-3 with 100 fresh seeds each (run numbers the tables never used), and
the completion probability, 95th-percentile end time and wire bytes are compared with Table.stats().

    python scripts/validate_tables.py              # about 3 minutes
Writes outputs/level1/table_validation.json."""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from smartqos_dl import config as C, level1 as L1, netsim as N, tables as T  # noqa: E402

CASES, RUNS, FIRST_RUN = 60, 100, 5001


def main():
    cache = L1.ImageCache.load("sandbox")
    rng = np.random.default_rng(C.MASTER_SEED + 9)
    out = {}
    for name in N.networks():
        if not (T.DIR / f"{name}.npz").exists():
            continue
        table = T.Table(name)
        sizes = rng.choice(cache.nbytes.ravel(), CASES).astype(int)
        pi, wi, ti = (rng.integers(0, len(a), CASES) for a in (table.payloads, table.windows, table.retries))
        rows = [(int(sizes[c]), int(table.payloads[pi[c]]), int(table.windows[wi[c]]), int(table.retries[ti[c]]), FIRST_RUN + k)
                for c in range(CASES) for k in range(RUNS)]
        df = N.sweep(name, rows)
        ok = df["complete"].to_numpy().reshape(CASES, RUNS).astype(bool)
        end = np.where(df["complete"] == 1, df["rx_complete_ms"], df["sender_ms"]).reshape(CASES, RUNS)
        wire = df["wire_bytes"].to_numpy().reshape(CASES, RUNS)
        st = table.stats(sizes)
        pick = lambda A: A[np.arange(CASES), pi, wi, ti]  # noqa: E731
        p_tab, t_tab, w_tab = pick(st["p_ok"]), pick(st["t95"]), pick(st["wire"])
        p_sim, t_sim, w_sim = ok.mean(1), np.percentile(end, 95, axis=1), wire.mean(1)
        se = np.sqrt(p_sim * (1 - p_sim) / RUNS + p_tab * (1 - p_tab) / T.SEEDS)       # both sides are samples
        out[name] = dict(cases=CASES, runs_per_case=RUNS,
                         p_ok_abs_error_mean=float(np.abs(p_sim - p_tab).mean()), p_ok_abs_error_max=float(np.abs(p_sim - p_tab).max()),
                         p_ok_within_2_se=float((np.abs(p_sim - p_tab) <= 2 * se + 1e-9).mean()),
                         t95_rel_error_median=float(np.median(np.abs(t_tab - t_sim) / t_sim)),
                         t95_rel_error_p90=float(np.percentile(np.abs(t_tab - t_sim) / t_sim, 90)),
                         wire_rel_error_median=float(np.median(np.abs(w_tab - w_sim) / w_sim)),
                         wire_rel_error_max=float(np.max(np.abs(w_tab - w_sim) / w_sim)))
        r = out[name]
        print(f"{name}: completion probability off by {r['p_ok_abs_error_mean']:.3f} on average (max {r['p_ok_abs_error_max']:.3f}, "
              f"{100 * r['p_ok_within_2_se']:.0f}% within 2 SE); t95 off by {100 * r['t95_rel_error_median']:.1f}% (median), "
              f"{100 * r['t95_rel_error_p90']:.1f}% (90th pct); wire bytes {100 * r['wire_rel_error_median']:.2f}%", flush=True)
    (C.OUT / "level1").mkdir(parents=True, exist_ok=True)
    json.dump(out, open(C.OUT / "level1" / "table_validation.json", "w"), indent=1)


if __name__ == "__main__":
    main()
