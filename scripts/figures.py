"""Figures (plan Day 13), 300 dpi PNG in outputs/figures/."""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from smartqos_dl import config as C, enhance as E, pipeline as P  # noqa: E402
sys.path.insert(0, str(Path(__file__).resolve().parent))
from stats import frontier_bpp, deltas  # noqa: E402

FIG = C.OUT / "figures"
LAB = {"none": "Baseline (cubic)", "classical": "Traditional DIP", "dl:D_pure_rgb_full": "Plain CNN (pure DL)", "dl:D_pure_rgb": "Plain CNN, small",
       "hybrid": "Hybrid DIP+DL+Opt", "dncnn3": "DnCNN-3 (pretrained)", "dl:A1_y_plain": "A1 luma CNN",
       "dl:A3_y_cond_grid": "A3 + q,r & grid inputs", "dl:A4_y_cond_grid_ssim": "A4 + SSIM loss",
       "dl:H_core": "H core (3000 steps)", "dl:A5_ycc_cond_grid_ssim": "A5 joint YCbCr"}
COL = {"none": "#888888", "classical": "#1f77b4", "dl:D_pure_rgb_full": "#ff7f0e", "hybrid": "#2ca02c"}
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False})


def fig_frontier(df):
    targets = np.round(np.arange(0.60, 0.971, 0.01), 3)
    fig, ax = plt.subplots(figsize=(5.2, 3.6))
    imgs = C.KODAK_TEST + C.KODAK_EXTRA
    for m in ["none", "classical", "dl:D_pure_rgb_full", "hybrid"]:
        xs, ys = [], []
        for s in targets:
            vals = []
            for i in imgs:
                pts = df[(df.image == i) & (df.method == m)][["bpp", "ssim"]].values.tolist()
                b = frontier_bpp(pts, s)
                if b is None:
                    vals = None; break
                vals.append(b)
            if vals:
                xs.append(np.exp(np.mean(np.log(vals)))); ys.append(s)
        ax.plot(xs, ys, label=LAB[m], color=COL[m], lw=1.8 if m in ("hybrid", "none") else 1.2)
    ax.set_xscale("log"); ax.set_xlabel("bits per pixel (geometric mean over 14 held-out images)")
    ax.set_ylabel("SSIM reached (best q, r)"); ax.grid(alpha=0.25, which="both")
    ax.legend(frameon=False); ax.set_title("Rate-quality frontier with receiver-side enhancement")
    fig.tight_layout(); fig.savefig(FIG / "fig_frontier.png", dpi=300); plt.close(fig)


def fig_search():
    res = json.load(open(C.OUT / "search_results.json"))
    pick = json.load(open(C.OUT / "chosen_arch.json"))["config"]
    fig, ax = plt.subplots(figsize=(4.6, 3.2))
    for r in res:
        ax.scatter(r["macs_per_px"] / 1e3, r["val_dssim"], s=46, zorder=3,
                   c="#2ca02c" if r["config"] == pick else "#1f77b4")
        ax.annotate(f'{r["config"]} ({r["params"]:,} params)', (r["macs_per_px"] / 1e3, r["val_dssim"]),
                    fontsize=7, xytext=(4, 3), textcoords="offset points")
    ax.set_xlabel("kMACs per output pixel"); ax.set_ylabel("validation SSIM gain\n(14 non-Kodak images, 600 steps)")
    ax.set_title("Architecture search: quality vs compute (green = chosen)"); ax.grid(alpha=0.25)
    fig.tight_layout(); fig.savefig(FIG / "fig_search.png", dpi=300); plt.close(fig)


def fig_ablation(tab):
    t = tab[tab.set == "test+extra"].set_index("method")
    order = ["classical", "dl:D_pure_rgb", "dl:D_pure_rgb_full", "dl:A1_y_plain", "dl:A3_y_cond_grid", "dl:A4_y_cond_grid_ssim",
             "dl:A5_ycc_cond_grid_ssim", "dl:H_core", "hybrid"]
    order = [m for m in order if m in t.index]
    fig, ax = plt.subplots(figsize=(6.2, 3.2))
    y = t.loc[order, "dssim"].values; lo = t.loc[order, "ci_lo"].values; hi = t.loc[order, "ci_hi"].values
    ax.bar(range(len(order)), y, yerr=[y - lo, hi - y], capsize=3,
           color=[COL.get(m, "#9ecae1") for m in order])
    ax.set_xticks(range(len(order))); ax.set_xticklabels([LAB[m] for m in order], rotation=30, ha="right")
    ax.set_ylabel("mean SSIM gain vs baseline\n(14 images, Day-6 grid, 95% CI)"); ax.axhline(0, color="k", lw=0.6)
    fig.tight_layout(); fig.savefig(FIG / "fig_ablation.png", dpi=300); plt.close(fig)


def fig_heatmap(df):
    imgs = C.KODAK_TEST + C.KODAK_EXTRA
    sub = df[df.image.isin(imgs)]
    h = deltas(sub, "hybrid").groupby(["q", "r"]).d.mean()
    c = deltas(sub, "classical").groupby(["q", "r"]).d.mean()
    M = (h - c).unstack("r")
    fig, ax = plt.subplots(figsize=(5.0, 3.4))
    im = ax.imshow(M.values, cmap="Greens", aspect="auto", origin="lower")
    ax.set_xticks(range(M.shape[1])); ax.set_xticklabels([f"{v:g}" for v in M.columns])
    ax.set_yticks(range(M.shape[0])); ax.set_yticklabels(M.index)
    for a in range(M.shape[0]):
        for b in range(M.shape[1]):
            ax.text(b, a, f"{M.values[a, b]*1e3:.0f}", ha="center", va="center", fontsize=6.5)
    ax.set_xlabel("resize ratio r"); ax.set_ylabel("JPEG quality q")
    ax.set_title("Hybrid minus traditional DIP: SSIM gain (x1000)")
    fig.colorbar(im, ax=ax, shrink=0.8); fig.tight_layout(); fig.savefig(FIG / "fig_heatmap.png", dpi=300); plt.close(fig)


def fig_crops():
    i, q, r = C.KODAK_TEST[0], 15, 0.5
    img = P.load_rgb(C.kodak_path(i)); H, W = img.shape[:2]
    _, dec = P.transmit(img, q, r)
    ys, xs = slice(H // 2 - 80, H // 2 + 80), slice(W // 2 - 120, W // 2 + 120)
    panels = [("Original", img)]
    for m in ["none", "classical", "dl:D_pure_rgb_full", "hybrid"]:
        o = E.Enhancer(m)(dec, q, r, (W, H))
        panels.append((f"{LAB[m]}\nSSIM {P.ssim_rgb(img, o):.4f}", o))
    fig, axs = plt.subplots(1, 5, figsize=(10, 2.3))
    for ax, (t, a) in zip(axs, panels):
        ax.imshow(a[ys, xs], interpolation="nearest"); ax.set_title(t, fontsize=7.5); ax.axis("off")
    fig.suptitle(f"kodim{i:02d}, q = {q}, r = {r} (full-image SSIM in titles)", fontsize=8)
    fig.tight_layout(); fig.savefig(FIG / "fig_crops.png", dpi=300); plt.close(fig)


def main():
    FIG.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(C.OUT / "eval_results.csv")
    tab = pd.read_csv(C.OUT / "results" / "gains_vs_baseline.csv")
    for f in (lambda: fig_frontier(df), fig_search, lambda: fig_ablation(tab), lambda: fig_heatmap(df), fig_crops):
        try:
            f()
        except Exception as e:  # keep going; report which figure failed
            print("figure failed:", repr(e))
    print("figures written to", FIG)


if __name__ == "__main__":
    main()
