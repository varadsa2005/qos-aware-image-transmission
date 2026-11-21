"""Python side of the NS-3 transport (research plan, Section 6B).

    transfer()   one image through scratch/qos-image-arq.cc with real bytes; returns per-packet arrival times
    sweep()      many transfers in a few NS-3 processes (about 2 ms each); used for tables and evaluations
    probe()      a short packet train that measures the link (rate, round trip, loss) for the policy

The built NS-3 program is found under $NS3_DIR/build/scratch (default ~/Documents/ns3-work/ns-3-dev, as in
ns3_bridge.py).  Build it once:   cp scratch/qos-image-arq.cc $NS3_DIR/scratch/ && cd $NS3_DIR && ./ns3 build
"""
from __future__ import annotations

import json
import os
import re
import subprocess
import tempfile
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

from . import config as C

DATA_HDR, LEGACY_HDR, LOWER = 12, 5, 30          # application header (new, legacy); UDP + IPv4 + PPP
NET_KEYS = ("rateMbps", "delayMs", "loss", "lossUnit", "refBytes", "geP", "geR", "geLossBad", "geLossGood", "qdisc",
            "cross", "crossLoad", "crossOnMs", "crossOffMs", "unLowMbps", "unHighMbps", "unMinMs", "unMaxMs",
            "startS", "stopS")


def ns3_dir() -> Path:
    return Path(os.environ.get("NS3_DIR", Path.home() / "Documents/ns3-work/ns-3-dev"))


@lru_cache(maxsize=None)
def binary(name: str = "qos-image-arq") -> Path:
    found = sorted((ns3_dir() / "build" / "scratch").glob(f"ns3*-{name}-*")) + \
        sorted((ns3_dir() / "build" / "scratch").glob(f"ns3*-{name}"))
    if not found:
        raise FileNotFoundError(
            f"NS-3 program '{name}' is not built in {ns3_dir()}/build/scratch.\n"
            f"  cp scratch/{name}.cc {ns3_dir()}/scratch/ && cd {ns3_dir()} && ./ns3 build {name}\n"
            f"Set NS3_DIR if NS-3 lives elsewhere.")
    return found[0]


@lru_cache(maxsize=None)
def networks() -> dict:
    nets = json.load(open(C.ROOT / "configs" / "networks.json"))
    for name, n in nets.items():
        n["name"] = name
        if "geMeanLoss" in n:                    # Gilbert-Elliott: P(good->bad) from the mean loss rate
            pi_bad = (n["geMeanLoss"] - n["geLossGood"]) / (n["geLossBad"] - n["geLossGood"])
            n["geP"] = n["geR"] * pi_bad / (1.0 - pi_bad)
            n.setdefault("loss", n["geMeanLoss"])
        n.setdefault("stopS", 3600.0)
    return nets


def network(name_or_dict) -> dict:
    return networks()[name_or_dict] if isinstance(name_or_dict, str) else name_or_dict


def net_args(net: dict) -> list[str]:
    return [f"--{k}={net[k]}" for k in NET_KEYS if k in net]


@dataclass
class Transfer:
    total: int
    delivered: int
    complete: bool
    sender_ms: float
    rx_complete_ms: float
    wire_bytes: int
    ack_bytes: int
    transmissions: int
    gave_up: int
    length: np.ndarray = field(repr=False, default=None)
    cls: np.ndarray = field(repr=False, default=None)
    offset: np.ndarray = field(repr=False, default=None)
    arrival_ms: np.ndarray = field(repr=False, default=None)
    tx_ms: list = field(repr=False, default=None)
    received: bytes | None = field(repr=False, default=None)
    header_bytes: int = DATA_HDR

    def arrived_by(self, deadline_ms: float | None = None) -> np.ndarray:
        a = self.arrival_ms
        return (a >= 0) if deadline_ms is None else ((a >= 0) & (a <= deadline_ms))

    def wire_bytes_by(self, deadline_ms: float | None = None) -> int:
        """Bytes the sender put on the wire up to the deadline (headers and retransmissions included)."""
        if deadline_ms is None:
            return int(self.wire_bytes)
        per = self.length + self.header_bytes + LOWER
        return int(sum(per[i] * int((np.asarray(t) <= deadline_ms).sum()) for i, t in enumerate(self.tx_ms)))

    def end_ms(self, deadline_ms: float | None = None) -> float:
        """When the receiver stops waiting: the last packet's arrival if everything arrives in time, else
        the deadline (or, without a deadline, the moment the sender gives up)."""
        if self.complete and (deadline_ms is None or self.rx_complete_ms <= deadline_ms):
            return float(self.rx_complete_ms)
        return float(self.sender_ms if deadline_ms is None else deadline_ms)


def read_report(path) -> dict:
    seq, cls, length, offset, arrival, tx = [], [], [], [], [], []
    for line in open(path):
        if line.startswith("#"):
            continue
        f = line.split()
        seq.append(int(f[0])); cls.append(int(f[1])); length.append(int(f[2])); offset.append(int(f[3]))
        arrival.append(float(f[4]))
        tx.append([] if f[6] == "-" else [float(v) for v in f[6].split(";")])
    return dict(cls=np.array(cls), length=np.array(length), offset=np.array(offset), arrival_ms=np.array(arrival),
                tx_ms=tx)


TCP_LOWER = 22                                   # IPv4 + PPP; the TCP header (with options) is counted per segment


def tcp_args(variant="cubic", min_rto_ms=1000.0, warm=False, conn_timeout_ms=1000.0) -> list[str]:
    """Extra NS-3 arguments that replace the UDP selective-repeat transport by TCP (payload = segment size)."""
    return ["--transport=tcp", f"--tcpVariant={variant}", f"--tcpMinRtoMs={min_rto_ms}",
            f"--tcpConnTimeoutMs={conn_timeout_ms}", f"--tcpWarm={int(bool(warm))}"]


def read_tcp_report(path) -> dict:
    """TCP report: handshake time, every data segment sent (ms, relative sequence, payload, wire bytes) and the
    receiver's in-order progress (ms, bytes)."""
    conn, failed, tx, rx = -1.0, False, [], []
    for line in open(path):
        f = line.split()
        if not f or f[0] == "#":
            continue
        if f[0] == "C":
            conn, failed = float(f[1]), f[2] == "1"
        elif f[0] == "T":
            tx.append([float(v) for v in f[1:5]])
        elif f[0] == "R":
            rx.append([float(f[1]), float(f[2])])
    return dict(connect_ms=conn, failed=failed, tx=np.array(tx).reshape(-1, 4), rx=np.array(rx).reshape(-1, 2))


def tcp_wire_by(rep: dict, deadline_ms: float | None = None) -> int:
    """Data bytes TCP put on the wire up to the deadline (headers and retransmissions included)."""
    tx = rep["tx"]
    return int(tx[:, 3].sum() if deadline_ms is None else tx[tx[:, 0] <= deadline_ms, 3].sum())


def write_plan(path, plan) -> None:
    """plan: (n, 3) rows of length, class (0 = critical), byte offset, in sending order."""
    np.savetxt(path, np.asarray(plan, dtype=np.int64), fmt="%d")


def _transport_args(payload, window, retries, crit_retries, legacy, timeout_ms, seed, run):
    a = [f"--payload={int(payload)}", f"--window={int(window)}", f"--retries={int(retries)}",
         f"--critRetries={int(crit_retries)}", f"--seed={int(seed)}", f"--run={int(run)}"]
    if legacy:
        a += ["--legacy=1", f"--rtoInitMs={timeout_ms}"]
    return a


def transfer(data: bytes | None, net, *, payload=1024, window=16, retries=3, crit_retries=8, plan=None,
             n_bytes: int | None = None, legacy=False, timeout_ms=500.0, seed=1, run=1) -> Transfer:
    """One transfer.  data = real file bytes (they travel through NS-3 and come back in .received), or None with
    n_bytes for a size-only run.  plan = packet plan from jpegslices.packet_plan (else equal-size packets)."""
    net = network(net)
    with tempfile.TemporaryDirectory() as td:
        td = Path(td)
        args = [str(binary())] + net_args(net) + _transport_args(payload, window, retries, crit_retries, legacy,
                                                                 timeout_ms, seed, run)
        args.append(f"--report={td / 'report.txt'}")
        if data is not None:
            (td / "in.bin").write_bytes(data)
            args += [f"--input={td / 'in.bin'}", f"--output={td / 'out.bin'}"]
        else:
            args.append(f"--bytes={int(n_bytes)}")
        if plan is not None:
            write_plan(td / "plan.txt", plan)
            args.append(f"--plan={td / 'plan.txt'}")
        res = subprocess.run(args, cwd=ns3_dir(), capture_output=True, text=True, timeout=3600)
        if res.returncode != 0:
            raise RuntimeError(f"NS-3 failed: {res.stderr[-500:]}")
        out = res.stdout

        def num(label, cast=float):
            return cast(re.search(rf"{label}:\s*(-?[\d.]+)", out).group(1))
        rep = read_report(td / "report.txt")
        received = (td / "out.bin").read_bytes() if data is not None else None
    return Transfer(total=num("Total packets", int), delivered=num("Unique packets received", int),
                    complete="Transfer completed: YES" in out, sender_ms=num("Transfer duration"),
                    rx_complete_ms=num("Receiver complete"), wire_bytes=num("Wire bytes", int),
                    ack_bytes=num("Ack bytes", int), transmissions=num("Packets transmitted", int),
                    gave_up=num("Packets abandoned", int), received=received,
                    header_bytes=LEGACY_HDR if legacy else DATA_HDR, **rep)


def sweep(net, rows, *, legacy=False, timeout_ms=500.0, crit_retries=8, seed=1, workers: int | None = None,
          extra_args=()) -> pd.DataFrame:
    """rows: iterable of (bytes, payload, window, retries, run) or dicts with those keys plus optional 'plan'
    (path) and 'report' (path).  Returns one result row per transfer, in input order (column 'id')."""
    net = network(net)
    rows = [r if isinstance(r, dict) else dict(zip(("bytes", "payload", "window", "retries", "run"), r)) for r in rows]
    if not rows:
        return pd.DataFrame()
    workers = max(1, min(workers or os.cpu_count() or 1, len(rows)))
    chunks = [list(range(k, len(rows), workers)) for k in range(workers)]
    base = [str(binary())] + net_args(net) + [f"--seed={int(seed)}", f"--critRetries={int(crit_retries)}"] + list(extra_args)
    if legacy:
        base += ["--legacy=1", f"--rtoInitMs={timeout_ms}"]

    def run_chunk(idx):
        with tempfile.TemporaryDirectory() as td:
            inp, out = Path(td) / "in.csv", Path(td) / "out.csv"
            with open(inp, "w") as f:
                for i in idx:
                    r = rows[i]
                    f.write(f"{i},{int(r['bytes'])},{int(r['payload'])},{int(r['window'])},{int(r['retries'])},"
                            f"{int(r['run'])},{r.get('plan') or '-'},{r.get('report') or '-'}\n")
            res = subprocess.run(base + [f"--sweep={inp}", f"--sweepOut={out}"], cwd=ns3_dir(), capture_output=True,
                                 text=True, timeout=24 * 3600)
            if res.returncode != 0:
                raise RuntimeError(f"NS-3 sweep failed: {res.stderr[-500:]}")
            return pd.read_csv(out)
    with ThreadPoolExecutor(workers) as ex:
        parts = list(ex.map(run_chunk, chunks))
    return pd.concat(parts).sort_values("id").reset_index(drop=True)


def probe(net, *, packets=24, payload=1000, seed=1, run=1) -> dict:
    """Measure the link with one packet train, as a sender would before choosing its settings: the receiver's
    arrival spacing gives the available rate, the first acknowledgement the round trip, and missing packets
    the loss rate."""
    t = transfer(None, net, n_bytes=packets * payload, payload=payload, window=packets, retries=0, seed=seed, run=run)
    a = t.arrival_ms
    got = a >= 0
    wire = payload + DATA_HDR + LOWER
    if got.sum() >= 3:
        idx = np.where(got)[0]
        span_ms = a[idx[-1]] - a[idx[0]]
        sent_between = idx[-1] - idx[0]          # packets that left after the first one arrived
        rate = sent_between * wire * 8 / (span_ms / 1000.0) / 1e6 if span_ms > 0 else float("nan")
    else:
        rate = float("nan")
    first = np.where(got)[0]
    one_way = float(a[first[0]] - t.tx_ms[first[0]][0]) if len(first) else float("nan")
    return dict(rate_mbps=float(rate), one_way_ms=one_way, loss=float(1.0 - got.mean()), packets=int(packets))
