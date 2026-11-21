"""Independent packet-level re-simulation of the NS-3 point-to-point bottleneck (audit of qos-scenarios.cc).
UDP: 1000 packets, 1024 B payload (+8 UDP +20 IP +2 PPP = 1054 B on the wire), one per ms from t = 1 s.
Device queue: DropTail 100 packets (as configured). Above it, three alternatives for the traffic-control layer:
  'none'    : no queue disc (packets that find the device queue full are dropped)
  'fifo1000': a 1000-packet FIFO queue disc (pfifo_fast-like, no AQM)
  'codel'   : FqCoDel with one flow = CoDel (target 5 ms, interval 100 ms, RFC 8289 control law)
Receive error model: each transmitted packet lost with probability p (as in the code)."""
import heapq, math, random, json
from pathlib import Path
import numpy as np
OUT = Path(__file__).resolve().parents[2] / "outputs" / "network_audit"

WIRE_BITS = 1054 * 8
SCEN = {"good": (10e6, 0.010, 0.001), "moderate": (2e6, 0.050, 0.02), "poor": (0.5e6, 0.100, 0.05)}
NS3 = {"good": (99.90, 10.8432, 0.0000), "moderate": (78.02, 1276.10, 3.0186), "poor": (37.64, 3097.83, 15.1201)}

def run(scn, disc, seed, target=0.005, interval=0.100, mtu=1500):
    rate, prop, perr = SCEN[scn]; T = WIRE_BITS / rate; rng = random.Random(seed)
    arrivals = [1.0 + i * 0.001 for i in range(1000)]
    dev = []                 # device queue: list of (arrival_time)
    qd = []                  # queue disc FIFO: list of (arrival_time, enqueue_time)
    busy_until = 0.0; delays = []; drops = 0
    # CoDel state
    st = dict(first_above=0.0, dropping=False, drop_next=0.0, count=0, lastcount=0)
    def do_dequeue(now):
        if not qd:
            st["first_above"] = 0.0; return None, False
        a, enq = qd.pop(0); soj = now - enq
        if soj < target or len(qd) * 1052 <= mtu:
            st["first_above"] = 0.0; return (a, enq), False
        if st["first_above"] == 0.0:
            st["first_above"] = now + interval; return (a, enq), False
        return (a, enq), now >= st["first_above"]
    def codel_dequeue(now):
        nonlocal drops
        p, ok = do_dequeue(now)
        if st["dropping"]:
            if not ok: st["dropping"] = False
            while st["dropping"] and now >= st["drop_next"]:
                drops += 1; st["count"] += 1
                p, ok = do_dequeue(now)
                if not ok: st["dropping"] = False
                else: st["drop_next"] += interval / math.sqrt(st["count"])
        elif ok:
            drops += 1; p, ok = do_dequeue(now); st["dropping"] = True
            delta = st["count"] - st["lastcount"]
            st["count"] = delta if (delta > 1 and now - st["drop_next"] < 16 * interval) else 1
            st["drop_next"] = now + interval / math.sqrt(st["count"]); st["lastcount"] = st["count"]
        return p
    def pull(now):           # move packets from the queue disc into free device-queue slots
        while len(dev) < 100 and qd:
            p = codel_dequeue(now) if disc == "codel" else qd.pop(0)
            if p is None: break
            dev.append(p[0])
    ev = [(t, 0, i) for i, t in enumerate(arrivals)]; heapq.heapify(ev)
    while ev:
        now, kind, _ = heapq.heappop(ev)
        if kind == 0:        # arrival at the IP/traffic-control layer
            if disc == "none":
                if len(dev) < 100 or busy_until <= now: dev.append(now)
                else: drops += 1
            else:
                cap = 1000 if disc == "fifo1000" else 10240
                if len(qd) < cap: qd.append((now, now)); pull(now)
                else: drops += 1
        # link: start a transmission whenever idle and the device queue has a packet
        if busy_until <= now and dev:
            a = dev.pop(0); start = now; busy_until = start + T
            if rng.random() >= perr: delays.append(busy_until + prop - a)
            heapq.heappush(ev, (busy_until, 1, -1))
            if disc != "none": pull(now)
    d = np.array(delays)
    jit = float(np.mean(np.abs(np.diff(d)))) if len(d) > 1 else 0.0
    return dict(pdr=len(d) / 10.0, delay_ms=1000 * float(d.mean()), jitter_ms=1000 * jit, queue_drops=drops)

if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    out = {}
    for scn in SCEN:
        for disc in ("none", "fifo1000", "codel"):
            rs = [run(scn, disc, s) for s in range(1, 6)]
            out[f"{scn}/{disc}"] = {k: round(float(np.mean([r[k] for r in rs])), 2) for k in rs[0]}
    for k, v in out.items():
        scn = k.split("/")[0]; n = NS3[scn]
        print(f"{k:20s} PDR {v['pdr']:6.2f}% (ns-3 {n[0]:6.2f})  delay {v['delay_ms']:8.1f} ms (ns-3 {n[1]:8.1f})  jitter {v['jitter_ms']:6.2f} (ns-3 {n[2]:6.2f})  qdrops {v['queue_drops']}")
    json.dump(out, open(OUT / "bottleneck_models.json", "w"), indent=1)
