"""Large-scale budget from measured unit costs (stage_costs.json, this machine: 2 vCPU, 8 GB RAM, no GPU).
Image cost per (image, sender setting) = encode/decode + none + classical + hybrid repair + SSIM and PSNR for each
of the 3 receivers; linear in pixels between the two measured sizes.  Network outcomes for complete-or-fail
delivery come from NS-3 transfer tables (ns3_costs.json: mean time per transfer of the built binary; doubled in the
budget for cross-traffic and long transfers).  All totals are CPU-hours on the measuring machine; wall time =
CPU-hours / workers."""
import json
import _paths
m = json.load(open(_paths.RESULTS / "stage_costs.json"))
NS3_S = json.load(open(_paths.RESULTS / "ns3_costs.json"))["mean_binary_ms"] / 1000.0
k, d = m["kodak_768x512"], m["div2k_like_2040x1356"]

def f(key, px):
    a = (px - k["pixels"]) / (d["pixels"] - k["pixels"])
    return k[key] + a * (d[key] - k[key])

def per_setting(px, receivers=("none", "classical", "hybrid")):
    """seconds for one sender setting on one image, with the given receivers and their metrics"""
    ms = f("transmit_ms", px) + sum(f(f"{r}_ms", px) + f("ssim_ms", px) + f("psnr_ms", px) for r in receivers)
    return ms / 1000.0

PX = {"coco": 640 * 480, "kodak": 768 * 512, "2k": 2040 * 1356}
S, S_HYB = 12, 4            # sender settings per test image; reduced protocol runs hybrid on 4 of them

def image_cost(kind, reduced=False):
    if not reduced:
        return S * per_setting(PX[kind])
    return S * per_setting(PX[kind], ("none", "classical")) + S_HYB * per_setting(PX[kind], ("hybrid",)) - S_HYB * f("transmit_ms", PX[kind]) / 1000

splits = {
    "optimisation (tuning cache, 432 settings each)": [("Kodak (existing cache)", 10, "kodak", 0.0), ("COCO train2017", 150, "coco", None), ("LSDIR train", 50, "2k", None)],
    "validation": [("COCO train2017", 800, "coco", None), ("LSDIR train", 100, "2k", None), ("CLIC validation", 102, "2k", None)],
    "test stage 1 (initial)": [("COCO val2017", 5000, "coco", None), ("DIV2K validation", 100, "2k", None), ("CLIC test", 428, "2k", None), ("Kodak test (6 + 8 unused)", 14, "kodak", None)],
    "test stage 2 (extended)": [("COCO test2017", 10000, "coco", None), ("LSDIR train, unseen", 1000, "2k", None)],
    "test stage 3 (50k probe)": [("COCO train2017, unseen", 35000, "coco", None)],
}
out = {"unit_costs_s": {kind: dict(per_setting_all_receivers=round(per_setting(px), 3), per_image_full=round(image_cost(kind), 2),
                                   per_image_reduced=round(image_cost(kind, True), 2)) for kind, px in PX.items()},
       "splits": {}}
cum_test = 0
for name, parts in splits.items():
    imgs = sum(n for _, n, _, _ in parts)
    if name.startswith("optimisation"):
        cpu = sum(n * 144 * per_setting(PX[kind]) for _, n, kind, fixed in parts if fixed is None) / 3600
        red = cpu
    else:
        cpu = sum(n * image_cost(kind) for _, n, kind, _ in parts) / 3600
        red = sum(n * image_cost(kind, True) for _, n, kind, _ in parts) / 3600
    row = dict(parts={p: n for p, n, _, _ in parts}, images=imgs, cpu_h_full=round(cpu, 1), cpu_h_reduced=round(red, 1),
               wall_h_2_workers=round(cpu / 2, 1), wall_h_8_workers=round(cpu / 8, 1))
    if name.startswith("test"):
        cum_test += imgs; row["cumulative_test_images"] = cum_test; row["result_rows"] = imgs * S * 3
    out["splits"][name] = row
cum = 0.0
for name, row in out["splits"].items():
    if name.startswith("test"):
        cum += row["cpu_h_full"]; row["cumulative_test_cpu_h_full"] = round(cum, 1)
# NS-3 transfer tables: 40 file-size bins x 3 payloads x 4 retry limits x 4 windows x 15 networks x 30 seeds
ns3_runs = 40 * 3 * 4 * 4 * 15 * 30
out["ns3_tables"] = dict(runs=ns3_runs, s_per_run=NS3_S, cpu_h=round(ns3_runs * NS3_S / 3600, 1), cpu_h_budget_2x=round(ns3_runs * 2 * NS3_S / 3600, 1))
out["ns3_validation"] = dict(runs=1000 * 3 * 15 * 2, cpu_h=round(1000 * 3 * 15 * 2 * NS3_S / 3600, 1))
# partial-delivery study on 1,000 test images: 3 networks x 4 loss levels x 3 seeds, hybrid repair + metrics
rep = per_setting(PX["coco"], ("hybrid",))
out["partial_delivery_study"] = dict(repairs=1000 * 3 * 4 * 3, cpu_h=round(1000 * 3 * 4 * 3 * rep / 3600, 1))
# Level-2 optimiser study: 3 networks x 4 methods x 5 runs x 200 evaluations; 1 evaluation = 10 images x 5 seeds
evals = 3 * 4 * 5 * 200
per_eval = 10 * 5 * (rep + NS3_S)
out["level2_optimiser_study"] = dict(evaluations=evals, s_per_evaluation_uncached=round(per_eval, 1),
                                     cpu_h_uncached=round(evals * per_eval / 3600, 1))
out["memory_peak_gb_per_worker_2k"] = round(m["peak_rss_mb"] / 1024, 2)
out["full_2k_50000_images_cpu_h"] = round(50000 * image_cost("2k") / 3600, 0)
# Level-2 grid for comparison: 12 q x 9 r x 4 k x 2 repairs x 4 retry limits x 3 deadlines, per network
out["level2_grid_per_network"] = dict(settings=12 * 9 * 4 * 2 * 4 * 3, cpu_h=round(12 * 9 * 4 * 2 * 4 * 3 * per_eval / 3600, 1))
out["nsga2_4880_level2_cpu_h_per_network"] = round(4880 * per_eval / 3600, 1)
out["qlognehvi_200_eval_cpu_min"] = round(200 * per_eval / 60, 0)
json.dump(out, open(_paths.RESULTS / "feasibility.json", "w"), indent=1)
print(json.dumps(out, indent=1))
