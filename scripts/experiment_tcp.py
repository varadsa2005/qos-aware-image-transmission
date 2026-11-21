"""UDP selective repeat or TCP?  The same files over the same simulated links, compared both ways.

The project's transport is an application-layer selective-repeat ARQ over UDP.  TCP is also reliable, so the
question is not reliability but time: which one gets an image to the receiver before its deadline?

Part 1 - transport.  Four file sizes on all 10 networks, 100 NS-3 runs each, 1,024-byte payloads (TCP segment
size 1,024 bytes):
    S0 stop-and-wait (UDP)          the team's transfer (window 1, fixed 500 ms timeout)
    UDP selective repeat w=16, 64   this project's transport, 3 retries per packet
    TCP, 10 configurations          Cubic (ns-3's default), NewReno, BBR and Westwood+ (designed for wireless loss);
                                    minimum timeout 1 s (RFC 6298) or 200 ms (Linux); Cubic also with a new
                                    connection per image (handshake counted); the others on an open connection
Part 2 - end to end.  The 60 held-out test images x 4 seeds on all 10 networks, at S0's own deadline D:
    S0                    the team's file over its stop-and-wait UDP transfer
    S0 + TCP              the same file over TCP (standard TCP, and the best TCP of part 1)
    Ours (UDP)            content-aware choice with the UDP transfer tables, told link, per-image bit budget
                          (the CA-fair system of experiment_limits.py)
    Ours + TCP            the same chooser, the same budget and the same deadline, but with TCP transfer tables
                          built the same way (18 sizes x 3 segment sizes x 24 seeds on each stored network) and
                          the image sent over TCP
The "best TCP" for part 2 is chosen from part 1 on the five stored networks only.
Part 3 - two checks with the best TCP.  matched: every system gets the bits S0 + best TCP actually spent on each
image (is the optimiser still worth having once TCP replaces stop-and-wait?); tight: half of S0's deadline.

    NS3_DIR=... python scripts/experiment_tcp.py                 # all three parts, about 20 minutes on 2 cores
    NS3_DIR=... python scripts/experiment_tcp.py --part transport
Writes outputs/tcp/transport_tcp.csv, e2e_tcp.csv, checks_tcp.csv and tcp.json."""
import os
os.environ.setdefault("OMP_NUM_THREADS", "1")
import argparse  # noqa: E402
import json  # noqa: E402
import sys  # noqa: E402
import tempfile  # noqa: E402
import time  # noqa: E402
from multiprocessing import Pool  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from smartqos_dl import config as C, level1 as L1, level2 as L2, netsim as N  # noqa: E402
from smartqos_dl import statx as X, systems as S, tables as T  # noqa: E402
from experiment_e2e import PER_SOURCE, merge, per_image, test_images  # noqa: E402
from experiment_limits import image_budget, s0_ratio  # noqa: E402

OUT = C.OUT / "tcp"
SIZES1, RUNS, PAY = (10_000, 30_000, 100_000, 300_000), 100, 1024
UDP_CFGS = {"S0 stop-and-wait (UDP)": dict(window=1, legacy=True),
            "UDP selective repeat w=16": dict(window=16),
            "UDP selective repeat w=64": dict(window=64)}
TCP_CFGS = {}
for _v, _vn in (("cubic", "Cubic"), ("newreno", "NewReno"), ("bbr", "BBR"), ("westwood", "Westwood+")):
    for _rto, _rn in ((1000.0, "RFC 1 s"), (200.0, "Linux 200 ms")):
        for _warm in ((False, True) if _v == "cubic" else (True,)):
            TCP_CFGS[f"TCP {_vn}, {_rn}, {'open' if _warm else 'new'} connection"] = dict(variant=_v, min_rto_ms=_rto, warm=_warm)
STANDARD_TCP = "TCP Cubic, RFC 1 s, new connection"


def finite_cap(x, cap=1e9):
    return np.where(np.isfinite(x), x, cap)


# ------------------------------------------------------------------------------------------ part 1: transport
def cell(job):
    net, size, label, kind, cfg = job
    rows = [(size, PAY, cfg.get("window", 1), 3, k) for k in range(1, RUNS + 1)]
    if kind == "udp":
        df = N.sweep(net, rows, legacy=cfg.get("legacy", False), timeout_ms=500.0, workers=1)
    else:
        df = N.sweep(net, rows, extra_args=N.tcp_args(**cfg), workers=1)
    ok = df["complete"].to_numpy().astype(bool)
    end = np.where(ok, df["rx_complete_ms"].to_numpy(), np.inf)
    return dict(network=net, role=N.network(net).get("role"), bytes=size, protocol=label, kind=kind,
                delivered=float(ok.mean()), t50_ms=float(np.percentile(end, 50, method="higher")),
                t95_ms=float(np.percentile(end, 95, method="higher")),
                mean_ms=float(end[ok].mean()) if ok.any() else float("inf"),
                wire_per_file_byte=float(df["wire_bytes"].mean() / size),
                retransmitted_share=float(((df["transmissions"] - df["total"]).clip(lower=0) / df["transmissions"]).mean()))


def part_transport(workers):
    jobs = [(n, s, lab, "udp", c) for n in N.networks() for s in SIZES1 for lab, c in UDP_CFGS.items()]
    jobs += [(n, s, lab, "tcp", c) for n in N.networks() for s in SIZES1 for lab, c in TCP_CFGS.items()]
    t0 = time.time()
    with Pool(workers) as pool:
        rows = pool.map(cell, jobs, chunksize=1)
    df = pd.DataFrame(rows)
    OUT.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT / "transport_tcp.csv", index=False)
    # best UDP selective repeat per cell (w = 16 or 64) and each TCP's t95 relative to it
    key = ["network", "bytes"]
    udp = df[df.protocol.str.startswith("UDP selective")].groupby(key)["t95_ms"].min().rename("udp_best_t95")
    s0 = df[df.protocol == "S0 stop-and-wait (UDP)"].set_index(key)["t95_ms"].rename("s0_t95")
    tcp = df[df.kind == "tcp"].join(udp, on=key).join(s0, on=key)
    tcp["log_ratio"] = np.log(finite_cap(tcp.t95_ms) / tcp.udp_best_t95)
    stored = tcp[tcp.role == "optimise"]
    rank = stored.groupby("protocol")["log_ratio"].mean().sort_values()
    best = str(rank.index[0])
    per_cfg = {p: dict(t95_over_udp_geomean_stored=float(np.exp(g[g.role == "optimise"].log_ratio.mean())),
                       t95_over_udp_geomean_unseen=float(np.exp(g[g.role == "unseen"].log_ratio.mean())),
                       cells_tcp_faster=int((g.t95_ms < g.udp_best_t95).sum()), cells=int(len(g)),
                       cells_tcp_beats_s0=int((g.t95_ms < g.s0_t95).sum()))
               for p, g in tcp.groupby("protocol")}
    summ = dict(runs=RUNS, payload=PAY, sizes=list(SIZES1), best_tcp=best, standard_tcp=STANDARD_TCP,
                per_tcp_config=per_cfg, seconds=round(time.time() - t0, 1))
    for p, v in sorted(per_cfg.items(), key=lambda kv: kv[1]["t95_over_udp_geomean_stored"]):
        print(f"{p:42s} t95 / UDP SR: stored {v['t95_over_udp_geomean_stored']:.2f}x, unseen "
              f"{v['t95_over_udp_geomean_unseen']:.2f}x | TCP faster in {v['cells_tcp_faster']}/{v['cells']} cells, "
              f"beats S0 in {v['cells_tcp_beats_s0']}/{v['cells']}", flush=True)
    print("best TCP on the stored networks:", best, flush=True)
    return summ


# ------------------------------------------------------------------------------------------ part 2: end to end
def tcp_table_job(job):
    net, label, cfg = job
    rows = [dict(bytes=int(s), payload=int(p), window=1, retries=0, run=k)
            for s in T.SIZES for p in T.PAYLOADS for k in range(1, T.SEEDS + 1)]
    df = N.sweep(net, rows, extra_args=N.tcp_args(**cfg), workers=1)
    shape = (len(T.SIZES), len(T.PAYLOADS), 1, 1, T.SEEDS)
    complete = df["complete"].to_numpy().astype(bool)
    end = np.where(complete, df["rx_complete_ms"].to_numpy(), df["sender_ms"].to_numpy())
    path = OUT / "tables" / f"{net}__{label.replace(' ', '_').replace(',', '').replace('+', 'plus')}.npz"
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, sizes=T.SIZES, payloads=T.PAYLOADS, windows=np.array([1]), retries=np.array([0]),
                        complete=complete.reshape(shape), end_ms=end.reshape(shape).astype(np.float32),
                        wire_bytes=df["wire_bytes"].to_numpy().reshape(shape).astype(np.float32),
                        meta=np.frombuffer(json.dumps(dict(network=net, tcp=cfg, label=label)).encode(), np.uint8))
    return net, label, str(path)


def load_table(path):
    tab = T.Table.__new__(T.Table)
    z = np.load(path)
    tab.name = Path(path).stem
    tab.sizes, tab.payloads, tab.windows, tab.retries = z["sizes"], z["payloads"], z["windows"], z["retries"]
    tab.complete, tab.end_ms, tab.wire = z["complete"], z["end_ms"], z["wire_bytes"]
    tab.meta = json.loads(bytes(z["meta"]).decode())
    tab.p_ok = tab.complete.mean(-1)
    tab.t95 = np.percentile(tab.end_ms, 95, axis=-1)
    tab.tmean = tab.end_ms.mean(-1)
    tab.wire_mean = tab.wire.mean(-1)
    return tab


def choose_tcp(img, context, tables, deadline_ms, max_bpp, sizes, profile="sandbox"):
    """choose_for_image with a TCP transfer table: (q, r, receiver, segment size).  Same rule as the UDP policy:
    best expected SSIM whose 95th-percentile time (plus receiver CPU) meets the guarded deadline and whose
    predicted wire bits meet the budget; if nothing meets both, the fastest setting."""
    net = S.nearest(context, list(tables))
    table, cache = tables[net], S._cache(profile)
    D = S.guarded_deadline(context, net, deadline_ms)
    H, W = img.shape[:2]
    px = float(H * W)
    st = table.stats(sizes)
    p_ok, t95, wire = (st[k][..., 0, 0] for k in ("p_ok", "t95", "wire"))            # (Q, R, P)
    ssim = cache.ssim.mean(0)                                                          # (Q, R, E)
    cpu = (cache.cpu_ms / (cache.pixels[:, None, None, None] / 1e6)).mean(0) * px / 1e6
    exp = p_ok[:, :, None, :] * ssim[:, :, :, None]
    tt = t95[:, :, None, :] + cpu[:, :, :, None]
    bpp = np.broadcast_to(wire[:, :, None, :] * 8.0 / px, exp.shape)
    ok = (tt <= D) & (bpp <= max_bpp)
    met = bool(ok.any())
    score = np.where(ok, exp - 1e-6 * bpp, -np.inf) if met else -tt
    a, b, e, p = np.unravel_index(int(np.argmax(score)), exp.shape)
    return dict(q=int(L1.QG[a]), r=float(L1.RG[b]), receiver=L1.ENH[e], payload=int(table.payloads[p]),
                exp_ssim=float(exp[a, b, e, p]), t95_ms=float(tt[a, b, e, p]), wire_bpp=float(bpp[a, b, e, p]),
                network=net, met=met)


def eval_tcp(name, ev, choices, seeds, cfg, Dl):
    """Send each image's chosen file over TCP; an image counts only if it is complete by D (as S0 and the UDP
    policy are scored).  Bits = data bytes TCP put on the wire up to D."""
    rows = []
    with tempfile.TemporaryDirectory() as td:
        for i, c in enumerate(choices):
            nbytes = len(ev._encoded(i, c["q"], c["r"], "base").data)
            for seed in seeds:
                rows.append(dict(bytes=nbytes, payload=c["payload"], window=1, retries=0, run=seed,
                                 report=f"{td}/r_{i}_{seed}.txt"))
        df = N.sweep(N.network(name), rows, extra_args=N.tcp_args(**cfg), workers=1)
        ssim, psnr, end, bpp, cpu, hs = [], [], [], [], [], []
        n = 0
        for i, c in enumerate(choices):
            img = ev.images[i][1]
            px = img.shape[0] * img.shape[1]
            s = dict(q=c["q"], r=c["r"], receiver=c["receiver"])
            p = ev._encoded(i, s["q"], s["r"], "base")
            for _seed in seeds:
                rep = N.read_tcp_report(rows[n]["report"])
                t_rx = float(df.rx_complete_ms[n])
                on_time = bool(df.complete[n]) and t_rx <= Dl
                if on_time:
                    sp = ev._full_score(i, s)
                    ssim.append(sp[0]), psnr.append(sp[1]), end.append(t_rx)
                    cpu.append(ev._cpu_ms(i, s, False, (p.height, p.width)))
                else:
                    ssim.append(0.0), psnr.append(0.0), end.append(Dl), cpu.append(0.0)
                bpp.append(N.tcp_wire_by(rep, Dl) * 8.0 / px)
                hs.append(rep["connect_ms"])
                n += 1
    return dict(ssim=np.array(ssim), psnr=np.array(psnr), end_ms=np.array(end), bpp=np.array(bpp), cpu_ms=np.array(cpu),
                decodable=float(np.mean(np.array(ssim) > 0)), complete=float(np.mean(np.array(ssim) > 0)),
                handshake_ms=float(np.mean([h for h in hs if h >= 0])) if any(h >= 0 for h in hs) else None)


def e2e_network(job):
    name, images, sizes, seeds, l1, factor, table_paths, tcp_labels = job
    t0 = time.time()
    Dl = float(l1["networks"][name]["s0"]["t95_ms"])
    ctx = S.context_of(name)
    ratio, _, _ = s0_ratio(name, Dl, seeds)
    safety = 1.0 / factor
    ev = L2.Evaluator(name, images, seeds=seeds)
    s0 = S.s0_setting(ctx)
    res = {"S0": ev.evaluate_legacy(s0["q"], s0["r"], s0["receiver"], s0["payload"], s0["retries"], s0["timeout_ms"],
                                    deadline_ms=Dl)}
    picks = {}
    fair, budgets = [], []
    for (iid, img), sz in zip(images, sizes):
        px = img.shape[0] * img.shape[1]
        bi = image_budget(name, ratio, sz, px) * safety
        budgets.append(bi)
        p = S.choose_for_image(img, ctx, "deadline", deadline_ms=Dl, max_bpp=bi, sizes=sz)
        picks.setdefault("Ours (UDP)", []).append(p)
        e1 = L2.Evaluator(name, [(iid, img)], seeds=seeds, costs=ev.costs)
        fair.append(e1.evaluate(L2.level1_as_level2(p), deadline_ms=Dl, strict=True))
    res["Ours (UDP)"] = merge(fair)
    for tag, label in tcp_labels.items():
        cfg = TCP_CFGS[label]
        res[f"S0 + {tag}"] = eval_tcp(name, ev, [dict(s0, payload=s0["payload"])] * len(images), seeds, cfg, Dl)
        tables = {n: load_table(table_paths[(n, label)]) for n in L1.load_policy()}
        ch = [choose_tcp(img, ctx, tables, Dl, budgets[i], sizes[i]) for i, (_, img) in enumerate(images)]
        picks[f"Ours + {tag}"] = ch
        res[f"Ours + {tag}"] = eval_tcp(name, ev, ch, seeds, cfg, Dl)
    k = len(seeds)
    base = per_image(res["S0"]["ssim"], k)
    out = dict(network=name, role=N.network(name).get("role"), deadline_ms=Dl, systems={}, picks={}, seconds=0.0)
    for sys_name, r in res.items():
        out["systems"][sys_name] = dict(ssim=float(r["ssim"].mean()), shown=float((r["ssim"] > 0).mean()),
                                        ssim_per_shown=float(r["ssim"][r["ssim"] > 0].mean()) if (r["ssim"] > 0).any() else 0.0,
                                        wire_bpp=float(r["bpp"].mean()), bits_vs_s0=float(r["bpp"].mean() / res["S0"]["bpp"].mean()),
                                        handshake_ms=r.get("handshake_ms"),
                                        minus_s0=X.paired(per_image(r["ssim"], k), base) if sys_name != "S0" else None)
    for tag in tcp_labels:
        out[f"Ours (UDP) minus Ours + {tag}"] = X.paired(per_image(res["Ours (UDP)"]["ssim"], k),
                                                         per_image(res[f"Ours + {tag}"]["ssim"], k))
        out[f"S0 + {tag} minus S0"] = X.paired(per_image(res[f"S0 + {tag}"]["ssim"], k), base)
    for sys_name, ch in picks.items():
        files = [len(ev._encoded(i, c["q"], c["r"], "base").data) for i, c in enumerate(ch)]
        out["picks"][sys_name] = dict(mean_q=float(np.mean([c["q"] for c in ch])), mean_r=float(np.mean([c["r"] for c in ch])),
                                      mean_file_kB=float(np.mean(files) / 1000), payloads={int(p): int(sum(c["payload"] == p for c in ch)) for p in T.PAYLOADS},
                                      receivers={e: int(sum(c["receiver"] == e for c in ch)) for e in L1.ENH})
    out["seconds"] = round(time.time() - t0, 1)
    print(f"{name:10s} D {Dl:6.0f} ms | " + " | ".join(f"{k2} {v['ssim']:.3f} ({100 * v['shown']:.0f}%, {v['bits_vs_s0']:.2f}x)"
                                                      for k2, v in out["systems"].items()), flush=True)
    return out


def part_e2e(workers, seeds, best_tcp):
    l1 = json.load(open(C.OUT / "level1" / "summary.json"))
    factor = float(json.load(open(C.OUT / "limits" / "limits.json"))["calibration"]["factor"])
    tcp_labels = {"standard TCP": STANDARD_TCP, "best TCP": best_tcp}
    if best_tcp == STANDARD_TCP:
        tcp_labels = {"standard TCP": STANDARD_TCP}
    t0 = time.time()
    stored = list(L1.load_policy())
    with Pool(workers) as pool:
        paths = pool.map(tcp_table_job, [(n, lab, TCP_CFGS[lab]) for n in stored for lab in set(tcp_labels.values())], chunksize=1)
    table_paths = {(n, lab): p for n, lab, p in paths}
    print(f"TCP tables: {len(paths)} in {time.time() - t0:.0f} s", flush=True)
    images = test_images(PER_SOURCE)
    sizes = [S.image_sizes(img) for _, img in images]
    with Pool(workers) as pool:
        results = pool.map(e2e_network, [(n, images, sizes, seeds, l1, factor, table_paths, tcp_labels) for n in N.networks()],
                           chunksize=1)
    rows = []
    for r in results:
        for k, v in r["systems"].items():
            rows.append(dict(network=r["network"], role=r["role"], deadline_ms=r["deadline_ms"], system=k,
                             **{kk: vv for kk, vv in v.items() if kk != "minus_s0"},
                             minus_s0=(v["minus_s0"] or {}).get("diff"),
                             minus_s0_lo=(v["minus_s0"] or {}).get("ci95", [None, None])[0],
                             minus_s0_hi=(v["minus_s0"] or {}).get("ci95", [None, None])[1]))
    pd.DataFrame(rows).to_csv(OUT / "e2e_tcp.csv", index=False)
    summ = dict(test_images=len(images), seeds=len(seeds), tcp_labels=tcp_labels, budget_factor=factor,
                networks={r["network"]: r for r in results}, seconds=round(time.time() - t0, 1))
    for tag in tcp_labels:
        d = [r[f"Ours (UDP) minus Ours + {tag}"] for r in results]
        summ[f"udp_minus_{tag.replace(' ', '_')}"] = dict(diff=[x["diff"] for x in d], ci_low=[x["ci95"][0] for x in d],
                                                         udp_better_everywhere=all(x["ci95"][0] > 0 for x in d))
    return summ


# ------------------------------------------------------------------------------------------ part 3: two checks
def check_network(job):
    """Two follow-up checks on the same images and seeds, with the best TCP.
    matched: every system gets the bits that S0 + best TCP actually spent on each image, so the optimiser is
             compared with the team's hand-set settings on equal terms, and UDP with TCP at equal bits.
    tight:   half of S0's deadline, the usual per-image budget: does the transport matter more when time is short?"""
    name, images, sizes, seeds, l1, factor, table_paths, best, mode = job
    Dl = float(l1["networks"][name]["s0"]["t95_ms"])
    ctx = S.context_of(name)
    safety = 1.0 / factor
    k = len(seeds)
    ev = L2.Evaluator(name, images, seeds=seeds)
    s0 = S.s0_setting(ctx)
    cfg = TCP_CFGS[best]
    tables = {n: load_table(table_paths[(n, best)]) for n in L1.load_policy()}
    if mode == "matched":
        D = Dl
        ref = eval_tcp(name, ev, [dict(s0)] * len(images), seeds, cfg, D)
        budgets = per_image(ref["bpp"], k) * safety
        res = {"S0 + best TCP": ref}
        ref_name = "S0 + best TCP"
    else:
        D = 0.5 * Dl
        ratio, _, _ = s0_ratio(name, Dl, seeds)
        budgets = [image_budget(name, ratio, sz, img.shape[0] * img.shape[1]) * safety for (_, img), sz in zip(images, sizes)]
        res = {"S0 + best TCP": eval_tcp(name, ev, [dict(s0)] * len(images), seeds, cfg, D)}
        ref_name = "Ours + best TCP"
    udp = []
    for (iid, img), sz, bi in zip(images, sizes, budgets):
        p = S.choose_for_image(img, ctx, "deadline", deadline_ms=D, max_bpp=float(bi), sizes=sz)
        e1 = L2.Evaluator(name, [(iid, img)], seeds=seeds, costs=ev.costs)
        udp.append(e1.evaluate(L2.level1_as_level2(p), deadline_ms=D, strict=True))
    res["Ours (UDP)"] = merge(udp)
    ch = [choose_tcp(img, ctx, tables, D, float(budgets[i]), sizes[i]) for i, (_, img) in enumerate(images)]
    res["Ours + best TCP"] = eval_tcp(name, ev, ch, seeds, cfg, D)
    base_bits = res["S0 + best TCP"]["bpp"].mean()
    out = dict(network=name, role=N.network(name).get("role"), mode=mode, deadline_ms=D, systems={})
    for sys_name, r in res.items():
        out["systems"][sys_name] = dict(ssim=float(r["ssim"].mean()), shown=float((r["ssim"] > 0).mean()),
                                        wire_bpp=float(r["bpp"].mean()), bits_vs_s0_tcp=float(r["bpp"].mean() / base_bits))
    out["Ours (UDP) minus Ours + best TCP"] = X.paired(per_image(res["Ours (UDP)"]["ssim"], k), per_image(res["Ours + best TCP"]["ssim"], k))
    if mode == "matched":
        for sys_name in ("Ours (UDP)", "Ours + best TCP"):
            out[f"{sys_name} minus {ref_name}"] = X.paired(per_image(res[sys_name]["ssim"], k), per_image(res[ref_name]["ssim"], k))
    print(f"[{mode}] {name:10s} D {D:6.0f} ms | " + " | ".join(f"{k2} {v['ssim']:.3f} ({100 * v['shown']:.0f}%, {v['bits_vs_s0_tcp']:.2f}x)"
                                                             for k2, v in out["systems"].items()), flush=True)
    return out


def part_checks(workers, seeds, best):
    l1 = json.load(open(C.OUT / "level1" / "summary.json"))
    factor = float(json.load(open(C.OUT / "limits" / "limits.json"))["calibration"]["factor"])
    stored = list(L1.load_policy())
    table_paths = {}
    for n in stored:
        p = OUT / "tables" / f"{n}__{best.replace(' ', '_').replace(',', '').replace('+', 'plus')}.npz"
        if not p.exists():
            tcp_table_job((n, best, TCP_CFGS[best]))
        table_paths[(n, best)] = str(p)
    images = test_images(PER_SOURCE)
    sizes = [S.image_sizes(img) for _, img in images]
    t0 = time.time()
    jobs = [(n, images, sizes, seeds, l1, factor, table_paths, best, mode) for mode in ("matched", "tight") for n in N.networks()]
    with Pool(workers) as pool:
        results = pool.map(check_network, jobs, chunksize=1)
    rows = [dict(network=r["network"], role=r["role"], mode=r["mode"], deadline_ms=r["deadline_ms"], system=k, **v)
            for r in results for k, v in r["systems"].items()]
    pd.DataFrame(rows).to_csv(OUT / "checks_tcp.csv", index=False)
    return dict(best_tcp=best, seconds=round(time.time() - t0, 1),
                matched={r["network"]: r for r in results if r["mode"] == "matched"},
                tight={r["network"]: r for r in results if r["mode"] == "tight"})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", choices=("transport", "e2e", "checks", "all"), default="all")
    ap.add_argument("--seeds", type=int, default=4)
    ap.add_argument("--workers", type=int, default=os.cpu_count())
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / "tcp.json"
    summ = json.load(open(path)) if path.exists() else {}
    if a.part in ("transport", "all"):
        summ["transport"] = part_transport(a.workers)
        json.dump(summ, open(path, "w"), indent=1, default=float)
    if a.part in ("e2e", "all"):
        best = summ.get("transport", {}).get("best_tcp", STANDARD_TCP)
        summ["e2e"] = part_e2e(a.workers, tuple(range(1, a.seeds + 1)), best)
        json.dump(summ, open(path, "w"), indent=1, default=lambda o: o.item() if hasattr(o, "item") else str(o))
    if a.part in ("checks", "all"):
        best = summ.get("transport", {}).get("best_tcp", STANDARD_TCP)
        summ["checks"] = part_checks(a.workers, tuple(range(1, a.seeds + 1)), best)
        json.dump(summ, open(path, "w"), indent=1, default=lambda o: o.item() if hasattr(o, "item") else str(o))
    print("done", flush=True)


if __name__ == "__main__":
    main()
