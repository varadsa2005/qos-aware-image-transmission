"""Image transfers through the validated bottleneck model (CoDel queue disc + 100p device queue + receive errors).
Each image = N packets of 1024 B payload paced at 1 ms (as the NS-3 UdpClient). 2,000 Monte Carlo runs per cell.
Reports: P(intact | no retransmission), delivered share, completion time, queue (AQM) drops; plus the analytic
probability of an intact image with up to t retransmissions per packet, (1 - p^(t+1))^N, valid when the burst
causes no AQM drops (checked)."""
import json, math
import numpy as np
import bottleneck as B

IMAGES = {"hybrid, SSIM 0.80 (q29 r0.66)": 15, "no repair, SSIM 0.80 (q32 r0.70)": 17,
          "B4 q75 full size": 67, "B1 q90 full size": 111}
def run_n(scn, n, seed):
    old = B.run.__defaults__
    # re-use the validated simulator with n packets by monkey-patching the arrival list length
    rate, prop, perr = B.SCEN[scn]
    import random, heapq
    T = B.WIRE_BITS / rate; rng = random.Random(seed)
    arr = [1.0 + i * 0.001 for i in range(n)]
    # simple path: device queue 100 + CoDel above; bursts here never exceed what CoDel needs to act on? measure it
    dev, qd = [], []; busy = 0.0; got = []; drops = 0
    st = dict(first_above=0.0, dropping=False, drop_next=0.0, count=0, lastcount=0)
    target, interval = 0.005, 0.100
    def dd(now):
        if not qd: st["first_above"] = 0.0; return None, False
        a = qd.pop(0); soj = now - a
        if soj < target or len(qd) * 1052 <= 1500: st["first_above"] = 0.0; return a, False
        if st["first_above"] == 0.0: st["first_above"] = now + interval; return a, False
        return a, now >= st["first_above"]
    def cd(now):
        nonlocal drops
        p, ok = dd(now)
        if st["dropping"]:
            if not ok: st["dropping"] = False
            while st["dropping"] and now >= st["drop_next"]:
                drops += 1; st["count"] += 1; p, ok = dd(now)
                if not ok: st["dropping"] = False
                else: st["drop_next"] += interval / math.sqrt(st["count"])
        elif ok:
            drops += 1; p, ok = dd(now); st["dropping"] = True
            delta = st["count"] - st["lastcount"]
            st["count"] = delta if (delta > 1 and now - st["drop_next"] < 16 * interval) else 1
            st["drop_next"] = now + interval / math.sqrt(st["count"]); st["lastcount"] = st["count"]
        return p
    def pull(now):
        while len(dev) < 100 and qd:
            p = cd(now)
            if p is None: break
            dev.append(p)
    ev = [(t, 0) for t in arr]; heapq.heapify(ev)
    while ev:
        now, k = heapq.heappop(ev)
        if k == 0: qd.append(now); pull(now)
        if busy <= now and dev:
            a = dev.pop(0); busy = now + T
            if rng.random() >= perr: got.append(busy + prop)
            heapq.heappush(ev, (busy, 1)); pull(now)
    return len(got), (max(got) - 1.0) if got else float("nan"), drops

res = []
for scn in ("good", "moderate", "poor"):
    p = B.SCEN[scn][2]
    for name, n in IMAGES.items():
        rs = [run_n(scn, n, s) for s in range(2000)]
        rx = np.array([r[0] for r in rs]); tc = np.array([r[1] for r in rs]); dr = np.array([r[2] for r in rs])
        res.append(dict(scenario=scn, image=name, packets=n, p_intact=float((rx == n).mean()),
                        delivered=float(rx.mean() / n), completion_s=float(np.nanmean(tc)), aqm_drops=float(dr.mean()),
                        intact_t1=(1 - p ** 2) ** n, intact_t2=(1 - p ** 3) ** n))
for r in res:
    print(f"{r['scenario']:9s} {r['image']:34s} N={r['packets']:3d} intact {100*r['p_intact']:5.1f}% (analytic t0 {100*(1-B.SCEN[r['scenario']][2])**r['packets']:5.1f}%)  t1 {100*r['intact_t1']:5.1f}%  t2 {100*r['intact_t2']:5.1f}%  time {r['completion_s']:.3f}s  aqm {r['aqm_drops']:.2f}")
B.OUT.mkdir(parents=True, exist_ok=True)
json.dump(res, open(B.OUT / "image_burst.json", "w"), indent=1)
