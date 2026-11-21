"""NS-3 transfer tables: what the network does to a file of a given size (research plan, Section 6A, Level 1).

With complete-or-fail delivery the network sees an image only through its size in bytes, so its effect can be
tabulated once per network: for every (file size, payload, window, retry limit) the table keeps each seed's
outcome (completed or not, end time, wire bytes).  Level 1 then scores any image setting by lookup.

    build(net)      run the grid through NS-3 (sweep mode) and save outputs/tables/<net>.npz
    Table(net)      load; .stats(nbytes) interpolates over file size
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np

from . import config as C, netsim as N

SIZES = np.unique(np.round(np.geomspace(600, 1_200_000, 18)).astype(np.int64))
PAYLOADS = np.array([512, 1024, 1400])
WINDOWS = np.array([1, 2, 4, 8, 12, 16, 24, 32, 64])
RETRIES = np.array([0, 1, 2, 3])
SEEDS = 24
DIR = C.OUT / "tables"


def build(net_name: str, workers: int | None = None, seeds: int = SEEDS, verbose: bool = True) -> Path:
    net = N.network(net_name)
    rows = [(int(s), int(p), int(w), int(t), run) for s in SIZES for p in PAYLOADS for w in WINDOWS for t in RETRIES
            for run in range(1, seeds + 1)]
    t0 = time.time()
    df = N.sweep(net, rows, workers=workers)
    shape = (len(SIZES), len(PAYLOADS), len(WINDOWS), len(RETRIES), seeds)
    complete = df["complete"].to_numpy().reshape(shape).astype(bool)
    end = np.where(df["complete"].to_numpy() == 1, df["rx_complete_ms"].to_numpy(), df["sender_ms"].to_numpy())
    DIR.mkdir(parents=True, exist_ok=True)
    path = DIR / f"{net_name}.npz"
    np.savez_compressed(path, sizes=SIZES, payloads=PAYLOADS, windows=WINDOWS, retries=RETRIES,
                        complete=complete, end_ms=end.reshape(shape).astype(np.float32),
                        wire_bytes=df["wire_bytes"].to_numpy().reshape(shape).astype(np.float32),
                        meta=np.frombuffer(json.dumps(dict(network=net, seeds=seeds, transfers=len(rows),
                                                           build_s=round(time.time() - t0, 1))).encode(), np.uint8))
    if verbose:
        print(f"{net_name}: {len(rows)} transfers in {time.time() - t0:.0f} s -> {path}", flush=True)
    return path


class Table:
    """Per-network lookup.  Axes of every returned array after the leading ones of `nbytes`:
    payload (3), window (9), retries (4)."""

    def __init__(self, net_name: str, directory: Path | None = None):
        z = np.load((directory or DIR) / f"{net_name}.npz")
        self.name = net_name
        self.sizes, self.payloads, self.windows, self.retries = z["sizes"], z["payloads"], z["windows"], z["retries"]
        self.complete, self.end_ms, self.wire = z["complete"], z["end_ms"], z["wire_bytes"]
        self.meta = json.loads(bytes(z["meta"]).decode())
        self.p_ok = self.complete.mean(-1)
        self.t95 = np.percentile(self.end_ms, 95, axis=-1)
        self.tmean = self.end_ms.mean(-1)
        self.wire_mean = self.wire.mean(-1)

    def _bracket(self, nbytes):
        b = np.clip(np.asarray(nbytes, float), self.sizes[0], self.sizes[-1])
        hi = np.clip(np.searchsorted(self.sizes, b, side="left"), 1, len(self.sizes) - 1)
        lo = hi - 1
        a = (b - self.sizes[lo]) / (self.sizes[hi] - self.sizes[lo])
        return lo, hi, a[..., None, None, None]

    def stats(self, nbytes) -> dict:
        """Completion probability (geometric interpolation: it decays with the packet count), 95th-percentile
        and mean end time, mean wire bytes (linear in size).  Sizes outside the grid are clamped for the
        probability and scaled in proportion for time and wire bytes."""
        lo, hi, a = self._bracket(nbytes)
        scale = (np.asarray(nbytes, float) / np.clip(np.asarray(nbytes, float), self.sizes[0], self.sizes[-1]))[..., None, None, None]
        eps = 1e-9
        p = np.exp((1 - a) * np.log(self.p_ok[lo] + eps) + a * np.log(self.p_ok[hi] + eps)) - eps
        lin = lambda T: ((1 - a) * T[lo] + a * T[hi]) * scale  # noqa: E731
        return dict(p_ok=np.clip(p, 0.0, 1.0), t95=lin(self.t95), tmean=lin(self.tmean), wire=lin(self.wire_mean))

    def on_time(self, nbytes, deadline_ms) -> np.ndarray:
        """P(complete and end time <= deadline), interpolated linearly over file size."""
        lo, hi, a = self._bracket(nbytes)
        ok = (self.complete & (self.end_ms <= deadline_ms)).mean(-1)
        return (1 - a) * ok[lo] + a * ok[hi]
