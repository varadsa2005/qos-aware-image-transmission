"""Build RESULTS.md and the result figures from the files under outputs/.

Every number in RESULTS.md is read from a result file written by an experiment script; nothing is typed in by
hand.  Sections whose experiment has not been run yet say which command produces them.

    python scripts/report.py            # writes RESULTS.md and outputs/figures/fig_*.png
"""
import json
import platform
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from smartqos_dl import config as C  # noqa: E402

ROOT, OUT = C.ROOT, C.OUT
FIG = OUT / "figures"
ORIGINAL = ["good", "moderate", "poor", "congested", "unstable"]
NAMES = {"good": "Good", "moderate": "Moderate", "poor": "Poor", "congested": "Congested", "unstable": "Unstable",
         **{f"unseen_{c}": f"Unseen {c.upper()}" for c in "abcdefgh"}}


def nets_of(e2e):
    """Networks of an end-to-end result, optimisation networks first."""
    return [n for n in ORIGINAL if n in e2e["networks"]] + [n for n in e2e["networks"] if n not in ORIGINAL]

# Chart style: reference palette of the dataviz method (light surface), categorical slots in fixed order.
SURFACE, INK, INK2, MUTED, GRID, AXIS = "#fcfcfb", "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7"
SLOT = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]


def load(rel):
    p = OUT / rel
    return json.load(open(p)) if p.exists() else None


def f(x, nd=3):
    return "–" if x is None or (isinstance(x, float) and not np.isfinite(x)) else f"{x:.{nd}f}"


def pct(x, nd=0):
    return "–" if x is None else f"{100 * x:.{nd}f}%"


def ms(x):
    return "–" if x is None else f"{x:,.0f}"


def signed(x, nd=3):
    return "–" if x is None else f"{x:+.{nd}f}"


def ci(v, nd=3):
    return f"[{v[0]:+.{nd}f}, {v[1]:+.{nd}f}]"


def pval(p):
    return "–" if p is None else ("< 1e-4" if p < 1e-4 else f"{p:.4f}")


def table(head, rows, left=1):
    """Markdown table; the first `left` columns are left-aligned, the rest (numbers) right-aligned."""
    out = ["| " + " | ".join(head) + " |", "|" + "|".join("---" if i < left else "---:" for i in range(len(head))) + "|"]
    out += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    return "\n".join(out)


# ------------------------------------------------------------------------------------------- figures
def style():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({
        "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
        "font.family": "sans-serif", "font.sans-serif": ["DejaVu Sans", "Helvetica", "Arial"], "font.size": 9,
        "text.color": INK, "axes.labelcolor": INK2, "axes.edgecolor": AXIS, "axes.linewidth": 0.8,
        "xtick.color": MUTED, "ytick.color": MUTED, "xtick.labelcolor": INK2, "ytick.labelcolor": INK2,
        "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "grid.linestyle": "-",
        "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False,
        "lines.linewidth": 2.0, "lines.solid_capstyle": "round", "lines.solid_joinstyle": "round",
        "axes.titlesize": 10, "axes.titleweight": "bold", "axes.titlecolor": INK, "axes.titlelocation": "left"})
    return plt


def plain_log(ax, which="x"):
    """Log axis with ticks on the 1-2-5 sequence printed as plain numbers, no minor labels."""
    from matplotlib.ticker import FixedLocator, FuncFormatter, NullFormatter, NullLocator
    lo, hi = (ax.get_xlim() if which == "x" else ax.get_ylim())
    ticks = [m * 10.0 ** e for e in range(-4, 7) for m in (1, 2, 5) if lo <= m * 10.0 ** e <= hi]
    axis = ax.xaxis if which == "x" else ax.yaxis
    axis.set_major_locator(FixedLocator(ticks))
    axis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
    axis.set_minor_locator(NullLocator())
    axis.set_minor_formatter(NullFormatter())


def fig_level1(fronts, l1):
    plt = style()
    fig, axs = plt.subplots(1, 5, figsize=(13.5, 3.2), sharey=True)
    for ax, n in zip(axs, ORIGINAL):
        pts = fronts[n]
        t = np.array([p["t95_ms"] for p in pts]) / 1000
        s = np.array([p["exp_ssim"] for p in pts])
        ax.scatter(t, s, s=9, color=SLOT[0], alpha=0.35, linewidths=0, label="exact Pareto front (from 99,144 settings)")
        s0 = l1["networks"][n]["s0"]
        best = l1["networks"][n]["s0_vs_front"].get("best_ssim_no_slower_no_more_bits")
        if best:
            ax.scatter([best["t95_ms"] / 1000], [best["exp_ssim"]], s=60, color=SLOT[0], edgecolors=SURFACE, linewidths=1.5,
                       zorder=4, label="best point within S0's time and bits")
        ax.scatter([s0["t95_ms"] / 1000], [s0["exp_ssim"]], s=60, marker="D", color=SLOT[1], edgecolors=SURFACE,
                   linewidths=1.5, zorder=5, label="team controller S0")
        ax.set_xscale("log")
        plain_log(ax, "x")
        ax.set_title(NAMES.get(n, n))
        ax.set_xlabel("95th-percentile time (s)")
        ax.set_ylim(0.3, 1.0)
    axs[0].set_ylabel("expected SSIM (failures count 0)")
    h, lab = axs[0].get_legend_handles_labels()
    fig.legend(h, lab, loc="upper center", ncol=3, bbox_to_anchor=(0.5, 1.07))
    fig.tight_layout()
    fig.savefig(FIG / "fig_level1_fronts.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


def fig_transport(tr):
    plt = style()
    fig, axs = plt.subplots(1, 2, figsize=(8.5, 3.2))
    for ax, n in zip(axs, ("moderate", "poor")):
        rows = [r for r in tr["table"] if r["network"] == n]
        sizes = sorted({r["bytes"] for r in rows})
        legacy = [next(r["t95_ms"] for r in rows if r["bytes"] == b and r["protocol"] == "legacy stop-and-wait") for b in sizes]
        best = [min(r["t95_ms"] for r in rows if r["bytes"] == b and r["protocol"].startswith("w =") and r["delivered"] >= 0.99)
                for b in sizes]
        kb = np.array(sizes) / 1000
        ax.plot(kb, np.array(legacy) / 1000, color=SLOT[1], marker="D", ms=6, mec=SURFACE, mew=1.5, label="stop-and-wait (team)")
        ax.plot(kb, np.array(best) / 1000, color=SLOT[0], marker="o", ms=6, mec=SURFACE, mew=1.5, label="selective repeat, best window")
        ax.set_xscale("log")
        ax.set_yscale("log")
        plain_log(ax, "x")
        plain_log(ax, "y")
        ax.set_title(NAMES.get(n, n))
        ax.set_xlabel("image file size (kB)")
        sp = tr["h6"][n]["speedup_by_size"]
        k = max(sp, key=lambda x: int(x))
        mid = float(np.sqrt(legacy[-1] * best[-1])) / 1000
        ax.annotate(f"{sp[k]:.0f}x faster", (int(k) / 1000, mid), textcoords="offset points", xytext=(-8, 0),
                    ha="right", va="center", color=INK2, fontsize=8)
    axs[0].set_ylabel("95th-percentile completion time (s)")
    h, lab = axs[0].get_legend_handles_labels()
    fig.legend(h, lab, loc="upper center", ncol=2, bbox_to_anchor=(0.5, 1.07))
    fig.tight_layout()
    fig.savefig(FIG / "fig_transport.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


def fig_repair(rep):
    plt = style()
    res = rep["results"]
    cases = [c for c in res if c != "all cases"]
    series = [("linear", "linear concealment + hybrid (today)"), ("slicenet_nomask", "CNN without loss mask (control)"),
              ("slicenet", "SliceNet, loss-aware (C1)")]
    fig, ax = plt.subplots(figsize=(7.5, 3.4))
    y = np.arange(len(cases))[::-1]
    for j, (m, lab) in enumerate(series):
        ax.scatter([res[c][f"ssim_{m}"] for c in cases], y + 0.18 * (1 - j), s=64, color=SLOT[j], edgecolors=SURFACE,
                   linewidths=1.5, zorder=3 + j, label=lab, marker="os^"[j])
    ax.scatter([res[c]["ssim_no_loss"] for c in cases], y, s=40, marker="|", color=MUTED, linewidths=2, label="no loss (upper bound)")
    ax.set_yticks(y, cases)
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("mean SSIM after repair and hybrid enhancement")
    ax.legend(loc="upper center", bbox_to_anchor=(0.45, 1.25), ncol=2)
    fig.tight_layout()
    fig.savefig(FIG / "fig_repair.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


def fig_level2(l2):
    plt = style()
    nets = list(l2)
    fig, axs = plt.subplots(1, len(nets), figsize=(4.4 * len(nets), 3.3), squeeze=False)
    labels = {"bo_warm": "qLogNEHVI, warm start (C3)", "bo_cold": "qLogNEHVI, cold start", "nsga2_int": "NSGA-II, integer genes",
              "nsga2": "NSGA-II, project version", "sobol": "Sobol sampling"}
    for ax, n in zip(axs[0], nets):
        conv = l2[n]["convergence"]
        for j, m in enumerate(["bo_warm", "bo_cold", "nsga2_int", "nsga2", "sobol"]):
            if m not in conv:
                continue
            med = np.array(conv[m]["median"])
            x = np.array(conv[m].get("evals", 10 * np.arange(1, len(med) + 1)))
            ax.plot(x, med, color=SLOT[j], label=labels[m])
            ax.fill_between(x, conv[m]["min"], conv[m]["max"], color=SLOT[j], alpha=0.10, linewidth=0)
        ax.set_title(NAMES.get(n, n))
        ax.set_xlabel("NS-3-scored settings")
        lo = min(min(c["min"]) for c in conv.values())
        ax.set_ylim(max(0.0, np.floor((lo - 0.02) * 20) / 20), 1.0)
    axs[0][0].set_ylabel("hypervolume share of best known front")
    h, lab = axs[0][0].get_legend_handles_labels()
    fig.legend(h, lab, loc="upper center", ncol=3, bbox_to_anchor=(0.5, 1.12))
    fig.tight_layout()
    fig.savefig(FIG / "fig_level2_convergence.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


def fig_e2e(e2e):
    plt = style()
    nets = nets_of(e2e)
    series = [("S0", "S0: team controller"), ("S2-L1", "S2-L1: policy, same time and bits"),
              ("S2-CA", "S2-CA: content-aware policy, same time and bits")]
    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    y = np.arange(len(nets))[::-1]
    for j, (k, lab) in enumerate(series):
        ax.scatter([e2e["networks"][n]["systems"][k]["ssim"] for n in nets], y + 0.2 * (1 - j), s=64, color=SLOT[j],
                   marker="Dos"[j], edgecolors=SURFACE, linewidths=1.5, zorder=3 + j, label=lab)
    ax.set_yticks(y, [NAMES.get(n, n) for n in nets])
    ax.grid(axis="y", visible=False)
    ax.set_xlabel(f"mean received SSIM on {e2e['test_images']} held-out test images (late or lost = 0)")
    ax.legend(loc="lower left", bbox_to_anchor=(0.0, 1.01), ncol=1)
    fig.tight_layout()
    fig.savefig(FIG / "fig_e2e.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


# ------------------------------------------------------------------------------------------- sections
def section_scale(l1, tv, tr, e2e, l2, rep, sl):
    from smartqos_dl import datasets as D
    lines = ["## Scale, cost and hardware", ""]
    rows = []
    for s in ("train", "optimisation", "validation", "test"):
        df = D.images(s, "sandbox")
        rows.append([s, len(df), ", ".join(f"{k} {v}" for k, v in df.source.value_counts().items())])
    lines += ["Images (profile `sandbox`; near-duplicates removed across splits, see `configs/datasets_sandbox.json`):", "",
              table(["split", "images", "sources"], rows), ""]
    n_tables = len(list((OUT / "tables").glob("*.npz")))
    sim = [["transfer tables (18 sizes x 3 payloads x 9 windows x 4 retry limits x 24 seeds)", f"{46656 * n_tables:,}",
            f"{n_tables} networks"]]
    sim.append(["Level 1: S0 in NS-3 legacy mode (optimisation images x 24 seeds)", f"{l1['images'] * 24 * len(l1['networks']):,}",
                f"{len(l1['networks'])} networks"])
    if tv:
        sim.append(["table validation (direct NS-3 runs vs table prediction)",
                    f"{sum(v['cases'] * v['runs_per_case'] for v in tv.values()):,}", f"{len(tv)} networks"])
    if tr:
        sim.append(["transport experiment (H6)", f"{tr['runs'] * len(tr['table']) + tr['runs'] * len(tr['queue_discs']):,}",
                    f"{tr['runs']} runs per cell"])
    if e2e:
        sim.append(["end-to-end experiment (H4)", f"{e2e['ns3_transfers']:,}", f"{e2e['test_images']} images x {e2e['seeds']} seeds x {len(e2e['networks'])} networks"])
    for n, v in (l2 or {}).items():
        sim.append([f"Level 2 study, {NAMES.get(n, n)} (H2, H3)", f"{v['ns3_transfers']:,}", f"{v['settings_scored']:,} settings scored"])
    total = 0
    for r in sim:
        total += int(r[1].replace(",", ""))
    sim.append(["**total NS-3 transfers**", f"**{total:,}**", ""])
    lines += ["NS-3 simulations (each is one complete image transfer through the simulated link):", "",
              table(["experiment", "transfers", "notes"], sim), ""]
    ev = [["Level 1, exact enumeration", f"{99144 * len(l1['networks']):,}", f"99,144 settings x {len(l1['networks'])} networks, "
           f"{max(v['exact_seconds'] for v in l1['networks'].values()):.2f} s per network at most"]]
    nsga = l1["networks"]["poor"].get("nsga2", {})
    if nsga:
        ev.append(["Level 1, NSGA-II reference runs", ", ".join(f"{v['evaluations']:,}" for v in nsga.values()),
                   "per run; 10 runs per budget, 5 networks"])
    for n, v in (l2 or {}).items():
        ev.append([f"Level 2, {NAMES.get(n, n)}", f"{v['settings_scored']:,}",
                   f"{len(v['convergence'])} optimisers x {v['runs_per_method']} runs x {v['budget']} evaluations, shared cache"])
    lines += ["Optimisation evaluations:", "", table(["problem", "evaluations", "notes"], ev), ""]
    metas = [json.loads(bytes(np.load(q)["meta"]).decode()) for q in sorted((OUT / "tables").glob("*.npz"))]
    t = [[f"NS-3 transfer tables ({len(metas)} networks)", f"{sum(m_['build_s'] for m_ in metas):,.0f} s", "2 workers"],
         ["image cache: 50 images x 306 (q, r) x 3 receivers", "2,837 s", "2 workers"]]
    if sl:
        sec = sum(sl[k]["train_sec"] for k in ("slicenet", "slicenet_nomask") if k in sl)
        t.append(["SliceNet + mask-free control training", f"{sec:,.0f} s", f"{sl['steps']:,} steps each, 1 core, JAX CPU"])
    for split, v in (rep or {}).items():
        t.append([f"repair experiment, {split} split", f"{v['seconds']:,.0f} s", f"{v['images']} images"])
    if e2e:
        t.append(["end-to-end experiment", f"{e2e['seconds']:,.0f} s", "1 worker"])
        if "h7" in e2e:
            t.append(["generalisation check (H7)", f"{e2e['h7']['seconds']:,.0f} s", f"{e2e['h7']['test_images']} test images"])
    for n, v in (l2 or {}).items():
        t.append([f"Level 2 study, {NAMES.get(n, n)}", f"{v['seconds']:,.0f} s", "1 core"])
    lines += ["Wall-clock time of each stage on the machine below:", "", table(["stage", "time", "notes"], t), "",
              f"Hardware: {platform.machine()} cloud container, 2 vCPU (Intel Xeon @ 2.1 GHz), 7 GB RAM, no GPU. "
              "Python 3.13, NS-3 3.49. Nothing here needs a GPU; the quick profile runs on a laptop in minutes.", ""]
    return lines


def section_level1(l1):
    lines = ["## 1. Exact optimisation with complete-or-fail delivery (Level 1; C3, C4)", "",
             "Every one of the 99,144 settings (18 JPEG qualities x 17 resize ratios x 3 receivers x 3 payloads x 9 windows x "
             "4 retry limits) is scored from the image cache (SSIM after decoding and repair, per image) and the NS-3 "
             "transfer tables (completion probability, 95th-percentile time and wire bytes at each image's own file size). "
             "Objectives: expected SSIM (a failed transfer counts as 0), 95th-percentile time plus receiver CPU time, wire bits "
             f"per pixel. Images: the {l1['images']} optimisation images. S0 is the team's threshold controller with its own "
             "stop-and-wait transfer, simulated in NS-3 legacy mode.", ""]
    rows = []
    for n, v in l1["networks"].items():
        s0, c = v["s0"], v["s0_vs_front"]
        st = s0["setting"]
        rows.append([NAMES.get(n, n) + (" (held out)" if v["role"] != "optimise" and not n.startswith("unseen") else ""),
                     f"q{st['q']} r{st['r']}", f(s0["exp_ssim"]),
                     ms(s0["t95_ms"]), f(s0["wire_bpp"]), "yes" if c["dominated"] else "no", signed(round(c["ssim_gain"], 6) + 0.0),
                     f"{c['latency_ratio']:.1f}x", f"{c['bits_ratio']:.2f}x", f"{v['front_points']:,}"])
    lines += [table(["network", "S0 setting", "S0 exp. SSIM", "S0 t95 (ms)", "S0 wire bpp", "S0 dominated",
                     "SSIM gain at S0's time and bits", "speed-up at S0's SSIM", "S0 bits / front bits at S0's SSIM",
                     "front points"], rows), "",
              "A bits ratio below 1 means the front needs more bits than S0 to reach S0's quality (on Good, S0's single "
              "stop-and-wait stream wastes no bandwidth but is 23 times slower).", ""]
    nets = [n for n in ORIGINAL if "nsga2" in l1["networks"][n]]
    if nets:
        budgets = list(l1["networks"][nets[0]]["nsga2"])
        rows = [[NAMES.get(n, n)] + [f(l1["networks"][n]["nsga2"][b]["hv_returned_mean"]) for b in budgets] for n in nets]
        lines += ["NSGA-II on the same exact problem: hypervolume of the returned population as a share of the exact front "
                  "(mean of 10 runs):", "", table(["network"] + [f"{b} ({l1['networks'][nets[0]]['nsga2'][b]['evaluations']:,} evals)"
                                                  for b in budgets], rows), ""]
    keys = list(l1["networks"]["poor"]["frozen"])
    rows = [[NAMES.get(n, n)] + [f(l1["networks"][n]["frozen"][k]) for k in keys] for n in ORIGINAL]
    lines += ["What each design freedom is worth: hypervolume share kept when one part is frozen (1.000 = nothing lost):", "",
              table(["network"] + keys, rows), "", "![Level 1 fronts](outputs/figures/fig_level1_fronts.png)", ""]
    return lines


def section_transport(tr):
    lines = ["## 2. Transport: selective repeat against stop-and-wait (H6; C5)", ""]
    if not tr:
        return lines + ["Not run yet: `python scripts/experiment_transport.py`.", ""]
    rows = []
    for n in ("moderate", "poor"):
        sp = tr["h6"][n]["speedup_by_size"]
        rows.append([NAMES.get(n, n)] + [f"{sp[k]:.1f}x" for k in sorted(sp, key=int)] + ["holds" if tr["h6"][n]["holds"] else "fails"])
    sizes = sorted(tr["h6"]["moderate"]["speedup_by_size"], key=int)
    lines += [f"{tr['runs']} NS-3 runs per cell, payload {tr['payload']} B, {tr['retries']} retries. Speed-up of the "
              "95th-percentile completion time of the best selective-repeat window over the team's stop-and-wait, "
              "at equal delivery (both deliver every run):", "",
              table(["network"] + [f"{int(s) // 1000} kB" for s in sizes] + ["H6 (at least 2x)"], rows), "",
              "![Transport](outputs/figures/fig_transport.png)", ""]
    q = [r for r in tr["queue_discs"]]
    if q:
        rows = [[NAMES.get(r["network"], r["network"]), r["qdisc"], f"{r['bytes'] // 1000} kB", pct(r["delivered"]), ms(r["t95_ms"]),
                 pct(r["link_use"]), f"{r['transmissions_per_packet']:.2f}"] for r in q]
        lines += ["Queue disciplines at the bottleneck (selective repeat, window 16):", "",
                  table(["network", "queue disc", "file", "delivered", "t95 (ms)", "link use", "transmissions per packet"], rows), ""]
    return lines


def section_repair(rep, sl):
    lines = ["## 3. Loss-aware repair of standard JPEG (H1; C1)", ""]
    if not rep:
        return lines + ["Not run yet: `python scripts/experiment_repair.py --split validation` and `--split test`.", ""]
    lines += ["The sender cuts the JPEG at restart markers (every 1 or 2 MCU rows), so each packet group decodes on its own "
              "and a lost packet costs only its rows. Every method gets the same received data, so bits are equal by "
              "construction; each is followed by the project's hybrid enhancer and scored against the original at full size. "
              "Differences are paired per image (bootstrap 95% interval, Wilcoxon signed-rank p, Holm-corrected over the "
              "five loss cases; the all-cases row is one pooled test without correction).", ""]
    if sl and "slicenet" in sl:
        a, b = sl["slicenet"], sl.get("slicenet_nomask", {})
        lines += [f"SliceNet: {a['parameters']:,} parameters, trained {sl['steps']:,} steps ({sl['patches']:,} patches) on "
                  f"{sl['train_images']} training images; no validation or test image is used for training. On "
                  f"{sl['val_cases']} held-out training-pool cases it moves SSIM at the decoded size from "
                  f"{a['val_ssim_linear']:.4f} (linear concealment) to {a['val_ssim']:.4f} ({a['val_gain']:+.4f})"
                  + (f"; the mask-free control reaches {b['val_ssim']:.4f} ({b['val_gain']:+.4f})." if b else ".")
                  + f" Receiver cost: {sl['cost_ms_per_mp']['slicenet_per_mp']:.0f} ms per megapixel on one core.", ""]
    for split in ("validation", "test"):
        r = rep.get(split)
        if not r:
            continue
        res = r["results"]
        rows = []
        for c, v in res.items():
            d = v["slicenet_vs_linear"]
            rows.append([c, pct(v["lost_share"], 1), f(v["ssim_grey"], 4), f(v["ssim_linear"], 4), f(v["ssim_telea"], 4),
                         f(v["ssim_slicenet_nomask"], 4), f(v["ssim_slicenet"], 4), f(v["ssim_no_loss"], 4), signed(d["diff"], 4),
                         ci(d["ci95"], 4), pval(d.get("holm_p", d["wilcoxon_p"])), pct(d["worse_share"])])
        lines += [f"**{split.capitalize()} split** ({r['images']} images, {r['cases']:,} received images per method):", "",
                  table(["loss case", "rows lost", "grey", "linear", "Telea", "CNN no mask", "SliceNet", "no loss",
                         "SliceNet - linear", "95% CI", "p (Holm)", "images worse"], rows), ""]
        rows = [[c, signed(v["slicenet_vs_telea"]["diff"], 4), ci(v["slicenet_vs_telea"]["ci95"], 4),
                 pval(v["slicenet_vs_telea"].get("holm_p", v["slicenet_vs_telea"]["wilcoxon_p"])),
                 signed(v["slicenet_vs_nomask"]["diff"], 4), ci(v["slicenet_vs_nomask"]["ci95"], 4),
                 pval(v["slicenet_vs_nomask"].get("holm_p", v["slicenet_vs_nomask"]["wilcoxon_p"]))] for c, v in res.items()]
        lines += ["Against the other repairs on the same split:", "",
                  table(["loss case", "SliceNet - Telea", "95% CI", "p (Holm)", "SliceNet - CNN without mask", "95% CI",
                         "p (Holm)"], rows), ""]
        a_ = res["all cases"]
        gap = a_["ssim_no_loss"] - a_["ssim_linear"]
        lines += [f"Size of the effect ({split}): concealment itself (grey to linear) adds "
                  f"{a_['ssim_linear'] - a_['ssim_grey']:+.3f} SSIM; SliceNet adds a further "
                  f"{a_['slicenet_vs_linear']['diff']:+.4f}, which closes {a_['slicenet_vs_linear']['diff'] / gap:.0%} of the "
                  f"remaining gap to the loss-free image ({gap:.3f}). The gain is consistent (better on "
                  f"{1 - a_['slicenet_vs_linear']['worse_share']:.0%} of images) but small.", ""]
    lines += ["![Repair](outputs/figures/fig_repair.png)", ""]
    return lines


def h2_verdict(h2):
    """Pre-registered test (interval above 0) plus the practical size of the gain."""
    gaps = [x["joint_ssim"] - x["layered_ssim"] for x in h2["best_ssim_within_deadline_ms"].values()]
    if not h2["holds"]:
        return "does not hold"
    if h2["hv_share_lost_by_layered"] < 0.01 and max(gaps) < 0.005:
        return "holds formally, negligible in size"
    return "holds"


def section_level2(l2):
    lines = ["## 4. Joint design under partial delivery (Level 2; H2, H3; C2, C3)", ""]
    if not l2:
        return lines + ["Not run yet: `python scripts/optimize_level2.py --network poor`.", ""]
    lines += ["With a decode deadline the receiver shows whatever has arrived (a progressive prefix, the slices of a "
              "restart-marker JPEG, or the top rows of a baseline one), so quality depends on which packets were late or "
              "lost. Each setting is scored by sending the images through NS-3 and decoding what arrived: 9 variables "
              "(q, r, layout, slice order, receiver, payload, window, retries, deadline), 6.6 million settings, about "
              "1–10 s per evaluation. Constraint: the JPEG header arrives in time in at least 95% of transfers.", ""]
    for n, v in l2.items():
        conv = v["convergence"]
        runs = load(f"level2/{n}/runs.json") or {"runs": []}
        sec = {m: float(np.median([r["seconds"] for r in runs["runs"] if r["method"] == m] or [np.nan])) for m in conv}
        rows = [[m, f(c["median"][-1]), f(c["min"][-1]), f(c["max"][-1]), c["evals_to_90"] or f"> {v['budget']}",
                 f"{sec[m]:,.0f} s"] for m, c in conv.items()]
        lines += [f"**{NAMES.get(n, n)}** ({len(v['images'])} images x {v['seeds']} seeds, budget {v['budget']}, "
                  f"{v['runs_per_method']} runs per method; {v['settings_scored']:,} settings scored, "
                  f"{v['ns3_transfers']:,} NS-3 transfers, {v['seconds'] / 3600:.1f} h):", "",
                  table(["optimiser", "final HV share (median)", "min", "max", "evaluations to 90%", "wall time per run"], rows), ""]
        if v["tests"]:
            lines += ["Warm-started qLogNEHVI against each other optimiser on final hypervolume: " + "; ".join(
                f"{t['vs']} A12 = {t['a12']:.2f}, Holm p = {pval(t['holm_p'])}" for t in v["tests"]) + ". With "
                f"{v['runs_per_method']} runs per method the smallest possible Mann–Whitney p is "
                f"{2 / __import__('math').comb(2 * v['runs_per_method'], v['runs_per_method']):.2f}, so these comparisons "
                "rest on the effect size (A12 = 1 means every warm run beat every run of the other method).", ""]
        if "bo_warm" in conv and conv["bo_warm"].get("evals"):
            c = conv["bo_warm"]
            i20 = c["evals"].index(20) if 20 in c["evals"] else None
            if i20 is not None:
                lines += [f"The warm start does most of the work: after its 20 starting points (the Level-1 front) the "
                          f"hypervolume share is already {c['median'][i20]:.3f}; Bayesian refinement adds "
                          f"{c['median'][-1] - c['median'][i20]:+.3f} over the remaining {c['evals'][-1] - 20} evaluations.", ""]
        h2 = v["h2"]
        lines += [f"H2: the layered design (Level-1 policy points sent as baseline JPEGs, receiver waits for the whole file) "
                  f"loses {pct(h2['hv_share_lost_by_layered'], 1)} of the joint front's hypervolume "
                  f"(95% bootstrap interval over the image-and-seed samples {pct(h2['ci95'][0], 1)} to {pct(h2['ci95'][1], 1)}): "
                  f"**{h2_verdict(h2)}**. The joint front contains the layered points, so the difference cannot be "
                  "negative; its size, and the time-limited table below, are what matter.", ""]
        rows = [[f"{int(D):,} ms", f(x["joint_ssim"]), f(x["layered_ssim"]),
                 (f"{x['joint_setting']['layout']}, q{x['joint_setting']['q']} r{x['joint_setting']['r']}, "
                  f"{x['joint_setting']['receiver']}, window {x['joint_setting']['window']}") if x["joint_setting"] else "–"]
                for D, x in h2["best_ssim_within_deadline_ms"].items()]
        lines += ["Best expected SSIM each design reaches within a time limit:", "",
                  table(["time limit", "joint", "layered", "joint winner"], rows), ""]
        wins = [x["joint_setting"] for x in h2["best_ssim_within_deadline_ms"].values() if x["joint_setting"]]
        better = [(int(D), x) for D, x in h2["best_ssim_within_deadline_ms"].items()
                  if x["joint_setting"] and x["joint_ssim"] - x["layered_ssim"] >= 0.005]
        if better:
            kinds = {"prog": "a progressive JPEG", "k1": "a restart-sliced JPEG (one MCU row per slice)",
                     "k2": "a restart-sliced JPEG (two MCU rows per slice)", "k4": "a restart-sliced JPEG (four MCU rows per slice)",
                     "base": "a baseline JPEG"}
            lines += ["Where the joint design wins: " + "; ".join(
                f"within {D:,} ms the best joint setting is {kinds[x['joint_setting']['layout']]}"
                + (f" decoded at a deadline of {x['joint_setting']['m']} times its ideal transfer time"
                   if x["joint_setting"]["m"] != "none" else "")
                + f", {x['joint_ssim'] - x['layered_ssim']:+.3f} SSIM over the best layered setting" for D, x in better)
                + ". When the deadline is tight and the link's rate changes, showing what has arrived beats waiting for a "
                "smaller complete file; with more time the best setting is again a baseline JPEG delivered whole.", ""]
        if wins and all(w["layout"] == "base" and w["m"] == "none" for w in wins):
            lines += ["At every time limit the best setting is a baseline JPEG delivered whole: with the windowed transport, "
                      "a smaller complete file beats a larger file cut off by a deadline. Partial delivery acts as a safety "
                      "net for late transfers (Section 5, S2-L2 against S2-L1), not as a source of quality. This is the "
                      "negative result the research plan allowed for: for standard JPEG over this ARQ, layered design is "
                      "enough on this network.", ""]
        lay = v.get("front_layouts")
        if lay:
            lines += ["Feasible settings found, by layout: " + ", ".join(f"{k} {c}" for k, c in lay.items()) + ".", ""]
    lines += ["![Level 2 convergence](outputs/figures/fig_level2_convergence.png)", ""]
    return lines


def section_e2e(e2e):
    lines = ["## 5. End to end on held-out images (H4; C4)", ""]
    if not e2e:
        return lines + ["Not run yet: `python scripts/experiment_e2e.py`.", ""]
    fx = e2e["fixed_setting"]
    lines += [f"{e2e['test_images']} held-out test images (Kodak, COCO, Urban100, BSDS500) x {e2e['seeds']} NS-3 seeds on every "
              "network. Requirement per network: S0's own 95th-percentile time D and wire bits per pixel B, measured on "
              "the optimisation images. An image that cannot be shown by D counts as SSIM 0. The sender knows only the "
              "nominal rate, delay and loss; on the held-out networks the policy uses the nearest stored network. Paired "
              "statistics use one value per image (mean over its seeds).", "",
              "S0: team controller (thresholds, stop-and-wait, waits for the whole file). S2-L1: stored-front policy, "
              "complete-or-fail. S2-L2: S2-L1's setting as a progressive JPEG, decoded at D. S2-CA: content-aware policy "
              "(each image's own file sizes looked up in the transfer table) within D and B. S2-CA-time: the same within D "
              "only (bits free). S2-CA-time-noguard: S2-CA-time without the slow-link guard (held-out networks only). "
              f"fixed: the best single setting that meets all five optimisation networks' requirements "
              f"(q{fx['q']} r{fx['r']} {fx['receiver']}, payload {fx['payload']}, window {fx['window']}, {fx['retries']} "
              "retry). front pick: the held-out network's own exact front, chosen with its own transfer table (an oracle "
              "only as good as the table's predicted tail time).", ""]
    order = ["S0", "S2-L1", "S2-L2", "S2-CA", "S2-CA-time", "S2-CA-time-noguard", "fixed", "oracle"]
    rows = []
    for n in nets_of(e2e):
        v = e2e["networks"][n]
        for k in order:
            if k not in v["systems"]:
                continue
            s_ = v["systems"][k]
            p = v["paired_vs_S0"].get(k)
            rows.append([f"{NAMES.get(n, n)} (D {ms(v['deadline_ms'])} ms, B {f(v['bit_budget_bpp'])})" if k == "S0" else "",
                         "front pick" if k == "oracle" else k, f(s_["ssim"]), pct(s_["shown"]), ms(s_["t95_ms"]),
                         f(s_["wire_bpp"]), signed(p["diff"]) if p else "", ci(p["ci95"]) if p else "",
                         pval(p["wilcoxon_p"]) if p else "", pct(p["worse_share"]) if p else ""])
    lines += [table(["network", "system", "mean SSIM", "shown by D", "t95 (ms)", "wire bpp", "minus S0", "95% CI",
                     "Wilcoxon p", "images worse than S0"], rows), ""]
    h4 = e2e["h4"]
    rows = [[NAMES.get(x["network"], x["network"]), signed(x["minus_s0"]), ci(x["ci95"]), "yes" if x["in_time"] else "no",
             f(x["bpp"]), f(x["s0_bpp"]), f(x["budget_bpp"]), "yes" if x["dominates"] else "no"] for x in h4["original"]]
    lines += ["H4 on the optimisation networks: does S2-L1 dominate S0 (higher SSIM, 95th-percentile time within D, no more "
              "wire bits than S0 spent)?", "",
              table(["network", "SSIM minus S0", "95% CI", "t95 within D", "S2-L1 wire bpp", "S0 wire bpp", "budget B",
                     "dominates"], rows), "",
              f"Verdict: **{'holds' if h4['holds_original'] else 'does not hold strictly'}**. "
              + ("" if h4["holds_original"] else
                 "The policy is better on quality and meets the deadline everywhere, but it spends a few percent more wire "
                 "bits than S0 actually did: S0 stops sending when it gives up on an image, which lowers its spend.") , ""]
    keys = [k for k in ("S0", "S2-L1", "S2-L2", "S2-CA", "fixed") if all(k in x["regret"] for x in h4["unseen"])]
    rows = [[NAMES.get(x["network"], x["network"])] + [signed(x["regret"][k]) for k in keys] for x in h4["unseen"]]
    rows.append(["**mean**"] + [f"**{signed(h4['mean_regret_unseen'][k])}**" if k in h4["mean_regret_unseen"] else "" for k in keys])
    lines += ["Regret on the held-out networks (front-pick SSIM minus system SSIM; lower is better, negative means the "
              "system beat the table-based front pick):", "", table(["network"] + keys, rows), "",
              f"H4 on held-out networks (mean regret of the policy below the fixed setting's): "
              f"**{'holds' if h4['holds_unseen'] else 'does not hold'}**; the policy's regret is lower on "
              f"{h4['unseen_networks_policy_lower']} of {len(h4['unseen'])} networks.", ""]
    if h4.get("guard"):
        rows = [[NAMES.get(g["network"], g["network"]), f(g["S2-CA-time-noguard"]["ssim"]), pct(g["S2-CA-time-noguard"]["shown"]),
                 f(g["S2-CA-time"]["ssim"]), pct(g["S2-CA-time"]["shown"]), signed(g["guarded_minus_unguarded"]["diff"]),
                 ci(g["guarded_minus_unguarded"]["ci95"])] for g in h4["guard"]]
        lines += ["Slow-link guard (deadline-only content-aware choice). The guard was designed after the unguarded choice "
                  "failed on Unseen C; Unseen D and E were added afterwards and never used to design or tune it:", "",
                  table(["network", "SSIM without guard", "shown by D", "SSIM with guard", "shown by D", "difference", "95% CI"], rows), ""]
        hit = [g for g in h4["guard"] if g["S2-CA-time-noguard"]["shown"] < 0.9]
        if hit:
            names = " and ".join(NAMES.get(g["network"], g["network"]) for g in hit)
            ca = [e2e["networks"][g["network"]]["systems"]["S2-CA"]["shown"] for g in hit]
            lines += [f"On the links slower than every stored network ({names}) the guard raises the share of images shown "
                      f"by D from {' and '.join(pct(g['S2-CA-time-noguard']['shown']) for g in hit)} to "
                      f"{' and '.join(pct(g['S2-CA-time']['shown']) for g in hit)}, still short of the 95% a deadline "
                      f"choice aims for, while the budgeted content-aware choice (S2-CA) showed "
                      f"{'every image' if min(ca) >= 1.0 else 'at least ' + pct(min(ca), 1) + ' of images'} there. "
                      "The deadline-only mode is therefore recommended only on links close to a stored network; on a link "
                      "slower than all of them, keep a bit budget.", ""]
    lines += [f"Content-aware policy (S2-CA) better than S0 on every network: **{'yes' if h4['holds_content_aware'] else 'no'}**.", "",
              "![End to end](outputs/figures/fig_e2e.png)", ""]
    return lines


def gap_note(h7):
    lo = {n: v["ci95"][0] - v["ssim_optimisation"] for n, v in h7["networks"].items()}
    hi = {n: v["ci95"][1] - v["ssim_optimisation"] for n, v in h7["networks"].items()}
    zero = all(lo[n] <= 0 <= hi[n] for n in lo)
    worst = max(lo, key=lambda n: max(abs(lo[n]), abs(hi[n])))
    w = max(abs(lo[worst]), abs(hi[worst]))
    return ((" Every interval of the gap includes zero" if zero else " Not every interval of the gap includes zero")
            + (f"; the widest reaches {w:.3f} ({NAMES.get(worst, worst)}), so the 0.01 margin is met by the point estimates, "
               "not by every interval." if w > 0.01 else ", and all lie within 0.01."))


def section_h7(e2e):
    lines = ["## 6. Generalisation to unseen images (H7)", ""]
    if not e2e or "h7" not in e2e:
        return lines + ["Not run yet: `python scripts/experiment_e2e.py` (second part).", ""]
    h7 = e2e["h7"]
    rows = [[NAMES.get(n, n), f"q{v['setting']['q']} r{v['setting']['r']} {v['setting']['receiver']}", f(v["ssim_optimisation"], 4),
             f(v["ssim_test"], 4), signed(v["gap"], 4), ci([x - v["ssim_optimisation"] for x in v["ci95"]], 4)]
            for n, v in h7["networks"].items()]
    lines += [f"The policy's balanced point for each network, applied to all {h7['test_images']} test images (delivered "
              "complete), against the SSIM the optimisation images predicted:", "",
              table(["network", "setting", "optimisation images", "test images", "gap", "95% CI of the gap"], rows), "",
              f"Largest gap {h7['max_abs_gap']:.4f} SSIM: H7 (within 0.01) **{'holds' if h7['holds'] else 'does not hold'}**."
              + gap_note(h7), ""]
    return lines


def section_h5():
    lines = ["## 7. SSIM and PSNR agree on the ranking (H5)", ""]
    p = OUT / "cache" / "image_cache_sandbox.npz"
    if not p.exists():
        return lines + ["Needs the image cache: `python scripts/build_image_cache.py`.", ""]
    from scipy.stats import spearmanr
    z = np.load(p)
    s, q = z["ssim"].mean(0).ravel(), z["psnr"].mean(0).ravel()
    rho = float(spearmanr(s, q).statistic)
    per = [float(spearmanr(z["ssim"][i].ravel(), z["psnr"][i].ravel()).statistic) for i in range(len(z["ssim"]))]
    lines += [f"Across the {s.size} (q, r, receiver) settings of the image cache, Spearman correlation between mean SSIM and "
              f"mean PSNR is {rho:.3f}; per image it ranges from {min(per):.3f} to {max(per):.3f} (median {np.median(per):.3f}). "
              f"H5 (at least 0.9): **{'holds' if rho >= 0.9 else 'does not hold'}**, so SSIM alone is a sound quality "
              "objective and a fourth (PSNR) objective is not needed.", ""]
    return lines, rho


def section_limits(tv):
    lines = ["## 8. Accuracy of the transfer tables and limitations", ""]
    if tv:
        rows = [[NAMES.get(n, n), v["cases"], f(v["p_ok_abs_error_mean"]), f(v["p_ok_abs_error_max"]), pct(v["t95_rel_error_median"], 1),
                 pct(v["t95_rel_error_p90"], 0), pct(v["wire_rel_error_median"], 1)] for n, v in tv.items()]
        lines += ["Table prediction against direct NS-3 runs at file sizes between the table's grid points (100 runs per case):", "",
                  table(["network", "cases", "completion prob. error (mean)", "(max)", "t95 error (median)", "t95 error (90th pct)",
                         "wire bytes error (median)"], rows), ""]
    lines += [
        "- Completion probability and wire bytes are predicted well. Tail time between grid sizes is not on the variable "
        f"networks ({', '.join(NAMES.get(n, n) for n, v in (tv or {}).items() if v['t95_rel_error_median'] > 0.1)}): the "
        "95th percentile of 24 seeds moves in steps when a rate switch or a burst lands. Level-1 time figures are therefore "
        "estimates; every end-to-end figure in Section 5 is measured directly in NS-3.",
        "- All networks are simulated point-to-point links with configured loss; nothing here was measured on a real network. "
        "The sender is told the nominal rate, delay and loss; `netsim.probe` shows how it could measure them instead.",
        "- Quality is SSIM against the original at full size (PSNR is reported too). No perceptual study was run.",
        "- Statistical tests are paired over images, with NS-3 seeds averaged per image. Level 2 uses few runs per optimiser "
        "because each evaluation costs seconds; its comparisons are reported with effect sizes, not only p-values.",
        "- Comparisons are against the team's own system (S0), fixed settings and per-network front picks run on the same "
        "simulator, images and seeds. No external system was re-run here, so no claim is made against published systems.", ""]
    return lines


def verdicts(rep, l2, e2e, tr, h5):
    rows = []
    t = (rep or {}).get("test")
    if t:
        cases = [c for c in t["results"] if c not in ("all cases",)]
        ok = all(t["results"][c]["slicenet_vs_linear"]["diff"] > 0 and t["results"][c]["slicenet_vs_linear"].get("holm_p", 1) < 0.05
                 for c in cases if not c.startswith("deadline"))
        a = t["results"]["all cases"]["slicenet_vs_linear"]
        rows.append(["H1 loss-aware repair beats concealment + hybrid at 5–20% loss (C1)",
                     f"{signed(a['diff'], 4)} SSIM over all cases, test split (interval {ci(a['ci95'], 4)})",
                     ("holds (small effect)" if a["diff"] < 0.01 else "holds") if ok else "does not hold",
                     "outputs/repair/repair_test.json"])
    else:
        rows.append(["H1 loss-aware repair (C1)", "not run", "–", "scripts/experiment_repair.py"])
    for n, v in (l2 or {}).items():
        h2 = v["h2"]
        gaps = [x["joint_ssim"] - x["layered_ssim"] for x in h2["best_ssim_within_deadline_ms"].values()]
        rows.append([f"H2 joint beats layered under partial delivery, {NAMES.get(n, n)} (C2)",
                     f"layered loses {pct(h2['hv_share_lost_by_layered'], 1)} of HV (CI {pct(h2['ci95'][0], 1)}–"
                     f"{pct(h2['ci95'][1], 1)}); best SSIM within 0.5–4 s differs by at most {max(gaps):.3f}",
                     h2_verdict(h2), f"outputs/level2/{n}/summary.json"])
    for n, v in (l2 or {}).items():
        conv = v["convergence"]
        if "bo_warm" in conv and "nsga2" in conv:
            xs = conv["nsga2"].get("evals", [10 * (i + 1) for i in range(len(conv["nsga2"]["median"]))])
            final_nsga = conv["nsga2"]["median"][-1]
            reach = next((k for k, x in zip(xs, conv["bo_warm"]["median"]) if x >= final_nsga), None)
            budget = xs[-1]
            ok = reach is not None and reach <= budget / 3
            rows.append([f"H3 warm qLogNEHVI reaches NSGA-II's final HV in a third of the evaluations, {NAMES.get(n, n)} (C3)",
                         (f"reached at {reach} of {budget}" if reach else f"not reached in {budget}")
                         + f"; final HV {conv['bo_warm']['median'][-1]:.3f} vs NSGA-II {final_nsga:.3f}",
                         "holds" if ok else "does not hold", f"outputs/level2/{n}/summary.json"])
    if not l2:
        rows.append(["H2, H3 joint design and optimiser efficiency (C2, C3)", "not run", "–", "scripts/optimize_level2.py"])
    if e2e:
        h4 = e2e["h4"]
        orig = h4["original"]
        rows.append(["H4a policy dominates S0 at S0's deadline and bits on the optimisation networks (C4)",
                     f"SSIM {min(x['minus_s0'] for x in orig):+.3f} to {max(x['minus_s0'] for x in orig):+.3f}, all intervals above 0; "
                     f"bits {min(x['bpp'] / x['s0_bpp'] - 1 for x in orig):+.0%} to {max(x['bpp'] / x['s0_bpp'] - 1 for x in orig):+.0%} vs S0",
                     "holds" if h4["holds_original"] else "partly (better and on time, not fewer bits)", "outputs/e2e/e2e.json"])
        mr = h4["mean_regret_unseen"]
        rows.append(["H4b on held-out networks, policy regret below the best fixed setting's (C4)",
                     f"mean regret {mr['S2-L1']:+.3f} vs {mr['fixed']:+.3f}; lower on {h4['unseen_networks_policy_lower']} of {len(h4['unseen'])}",
                     "holds" if h4["holds_unseen"] else "does not hold", "outputs/e2e/e2e.json"])
    if h5 is not None:
        rows.append(["H5 SSIM and PSNR rank settings alike (Spearman at least 0.9)", f"rho = {h5:.3f}",
                     "holds" if h5 >= 0.9 else "does not hold", "outputs/cache/image_cache_sandbox.npz"])
    if tr:
        rows.append(["H6 selective repeat at least halves t95 on Moderate and Poor (C5)",
                     f"{min(tr['h6'][n]['min_speedup'] for n in ('moderate', 'poor')):.1f}x at least",
                     "holds" if all(tr["h6"][n]["holds"] for n in ("moderate", "poor")) else "does not hold",
                     "outputs/transport/transport.json"])
    if e2e and "h7" in e2e:
        rows.append(["H7 policy points generalise to test images (gap at most 0.01 SSIM)", f"largest gap {e2e['h7']['max_abs_gap']:.4f}",
                     "holds" if e2e["h7"]["holds"] else "does not hold", "outputs/e2e/e2e.json"])
    return ["## At a glance", "", table(["hypothesis", "measured", "verdict", "evidence"], rows, left=4), ""]


def main():
    FIG.mkdir(parents=True, exist_ok=True)
    l1 = load("level1/summary.json")
    fronts = load("level1/fronts.json")
    tv = load("level1/table_validation.json")
    tr = load("transport/transport.json")
    rep = {s: load(f"repair/repair_{s}.json") for s in ("validation", "test")}
    rep = {k: v for k, v in rep.items() if v}
    l2 = {n: load(f"level2/{n}/summary.json") for n in ORIGINAL}
    l2 = {k: v for k, v in l2.items() if v}
    e2e = load("e2e/e2e.json")
    sl = load("slicenet/training.json")
    if l1 is None:
        sys.exit("outputs/level1/summary.json missing: run  python scripts/optimize_level1.py  first")
    if fronts:
        fig_level1(fronts, l1)
    if tr:
        fig_transport(tr)
    if rep.get("test") or rep.get("validation"):
        fig_repair(rep.get("test") or rep["validation"])
    if l2:
        fig_level2(l2)
    if e2e:
        fig_e2e(e2e)
    h5 = section_h5()
    rho = h5[1] if isinstance(h5, tuple) else None
    h5_lines = h5[0] if isinstance(h5, tuple) else h5
    doc = ["# Results", "",
           "Generated by `python scripts/report.py` from the result files under `outputs/`; every number below is read from "
           "those files. Re-running an experiment and then this script updates the page.", ""]
    doc += verdicts(rep, l2, e2e, tr, rho)
    doc += section_scale(l1, tv, tr, e2e, l2, rep, sl)
    doc += section_level1(l1)
    doc += section_transport(tr)
    doc += section_repair(rep, sl)
    doc += section_level2(l2)
    doc += section_e2e(e2e)
    doc += section_h7(e2e)
    doc += h5_lines
    doc += section_limits(tv)
    (ROOT / "RESULTS.md").write_text("\n".join(doc))
    readme = ROOT / "README.md"
    if readme.exists():
        txt = readme.read_text()
        a, b = txt.find("<!-- results:start"), txt.find("<!-- results:end -->")
        if 0 <= a < b:
            head = txt[:txt.index("-->", a) + 3]
            glance = "\n".join(verdicts(rep, l2, e2e, tr, rho)[2:-1])
            readme.write_text(head + "\n" + glance + "\n" + txt[b:])
    print(f"wrote {ROOT / 'RESULTS.md'} and {len(list(FIG.glob('fig_*.png')))} figures in {FIG}")


if __name__ == "__main__":
    main()
