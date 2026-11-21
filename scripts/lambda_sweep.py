"""Lambda sweep: L = (1 - lam) * L1 + lam * (1 - SSIM) for lam = 0.1 ... 0.9.

Same network (luma + q/r/grid inputs, 4 layers x 16 channels), training data, seed and
1,500-step budget as the ablation ladder, so lam = 0 (A3) and lam = 0.84 (A4) are directly
comparable reference points; only lam changes.  The best lam is SELECTED on the non-Kodak
validation set; the 14 held-out Kodak images are only reported afterwards (no test leakage)."""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.stats import t as tdist, wilcoxon  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from smartqos_dl import config as C, pipeline as P, train as T  # noqa: E402
import train_dl as TD  # noqa: E402

LAMS = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]
ARCH = dict(mode="y", cond=True, grid=True, s=1, D=4, C=16)
OUT = C.OUT / "lambda"


def ci95(x):
    x = np.asarray(x, float)
    h = tdist.ppf(0.975, len(x) - 1) * x.std(ddof=1) / np.sqrt(len(x))
    return float(x.mean()), float(x.mean() - h), float(x.mean() + h)


def train_all():
    OUT.mkdir(parents=True, exist_ok=True)
    f = OUT / "lambda_val.jsonl"
    done = {json.loads(l)["lam"] for l in open(f)} if f.exists() else set()
    bank = val = None
    for lam in LAMS:
        if lam in done:
            continue
        if bank is None:
            bank, val = TD.load_bank(), TD.prepared_val()
        p, _, sec = T.train(ARCH, bank, TD.ABL_STEPS, lam=lam, seed=C.MASTER_SEED, total_steps=TD.ABL_STEPS)
        v = T.validate(p, ARCH, val)
        T.save(C.CKPT / f"lam_{lam:.1f}.npz", p, ARCH, dict(lam=lam, steps=TD.ABL_STEPS, val_dssim=v, train_sec=sec))
        with open(f, "a") as fh:
            fh.write(json.dumps(dict(lam=lam, val_dssim=v, train_sec=round(sec, 1))) + "\n")
        print(f"lam {lam:.1f}: validation SSIM gain {v:+.5f} ({sec:.0f}s)", flush=True)


def test_all():
    f = OUT / "lambda_test.csv"
    done = set(pd.read_csv(f).image.unique()) if f.exists() else set()
    ev = pd.read_csv(C.OUT / "eval_results.csv")
    base = ev[(ev.method == "none") & ev.grid].set_index(["image", "q", "r"])
    models = {lam: T.load(C.CKPT / f"lam_{lam:.1f}.npz")[:2] for lam in LAMS}
    for i in C.KODAK_TEST + C.KODAK_EXTRA:
        if i in done:
            continue
        img = P.load_rgb(C.kodak_path(i))
        H, W = img.shape[:2]
        rows = []
        for q in C.GRID_Q:
            for r in C.GRID_R:
                _, dec = P.transmit(img, q, r)
                b = base.loc[(i, q, r)]
                for lam, (p, cfg) in models.items():
                    o = P.to_uint8(P.ycc2rgb(T.restore_ycc(p, cfg, dec, q, r, (W, H))))
                    rows.append(dict(image=i, q=q, r=r, lam=lam, dssim=P.ssim_rgb_fast(img, o) - b.ssim,
                                     dpsnr=P.psnr(img, o) - b.psnr))
        pd.DataFrame(rows).to_csv(f, mode="a", index=False, header=not f.exists())
        print("tested image", i, flush=True)


def summarise():
    val = {json.loads(l)["lam"]: json.loads(l)["val_dssim"] for l in open(OUT / "lambda_val.jsonl")}
    abl = {json.loads(l)["config"]: json.loads(l) for l in open(C.OUT / "ablation_results.jsonl")}
    val[0.0] = abl["A3_y_cond_grid"]["val_dssim"]
    val[0.84] = abl["A4_y_cond_grid_ssim"]["val_dssim"]
    te = pd.read_csv(OUT / "lambda_test.csv")
    ev = pd.read_csv(C.OUT / "eval_results.csv")
    ev = ev[ev.grid]
    b = ev[ev.method == "none"].set_index(["image", "q", "r"])
    for lam, m in ((0.0, "dl:A3_y_cond_grid"), (0.84, "dl:A4_y_cond_grid_ssim")):
        x = ev[ev.method == m].set_index(["image", "q", "r"])
        d = pd.DataFrame(dict(dssim=x.ssim - b.ssim, dpsnr=x.psnr - b.psnr)).reset_index()
        d["lam"] = lam
        te = pd.concat([te, d], ignore_index=True)
    best = max((l for l in LAMS), key=lambda l: val[l])           # selection: validation only, lam in 0.1..0.9
    per = te.groupby(["lam", "image"]).dssim.mean().unstack("lam")
    rows = []
    for lam in sorted(val):
        m, lo, hi = ci95(per[lam])
        dd = per[lam] - per[best]
        p = float(wilcoxon(dd).pvalue) if lam != best and (dd != 0).any() else np.nan
        g = te[te.lam == lam]
        rows.append(dict(lam=lam, val_dssim=val[lam], test_dssim=m, ci_lo=lo, ci_hi=hi,
                         test_dpsnr=float(g.groupby("image").dpsnr.mean().mean()),
                         harm_rate=float((g.dssim < -1e-4).mean()), vs_best_p=p,
                         beats_best_on=int((dd > 0).sum())))
    tab = pd.DataFrame(rows)
    tab.to_csv(OUT / "lambda_summary.csv", index=False)
    json.dump(dict(selected_lambda=best, rule="highest validation SSIM gain among lambda = 0.1 ... 0.9",
                   table=tab.to_dict("records")), open(OUT / "lambda_summary.json", "w"), indent=1, default=float)
    fig, ax = plt.subplots(figsize=(6.2, 3.6))
    t = tab.sort_values("lam")
    ax.plot(t.lam, t.val_dssim, marker="o", label="validation (non-Kodak, used to choose)")
    ax.plot(t.lam, t.test_dssim, marker="s", label="test (14 unseen Kodak images)")
    ax.fill_between(t.lam, t.ci_lo, t.ci_hi, alpha=0.15)
    ax.axvline(best, color="#14213d", ls="--", lw=0.8)
    ax.set_xlabel("lambda (weight of 1 - SSIM in the loss)")
    ax.set_ylabel("mean SSIM gain vs no enhancement")
    ax.legend(frameon=False, fontsize=8)
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(C.OUT / "figures" / "fig_lambda.png", dpi=300)
    plt.close(fig)
    pd.set_option("display.width", 200)
    print("selected lambda:", best)
    print(tab.round(5).to_string())


if __name__ == "__main__":
    train_all()
    test_all()
    summarise()
