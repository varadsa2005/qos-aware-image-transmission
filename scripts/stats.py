"""Statistics (plan Day 12) and rate savings at equal SSIM (plan Day 13).

Pairing is by image (per-image mean over the Day-6 grid cells), exactly as the plan
specifies.  Tests of 'enhancement > baseline' are one-sided exact Wilcoxon signed-rank
(the direction is fixed in advance); method-vs-method tests are two-sided; Holm-Bonferroni
at alpha = 0.05 within each family.  Note: with n = 6 the smallest possible one-sided p
is 1/64 = 0.0156 and two-sided 0.031, so the 14-image set (6 test + 8 never-used Kodak
images) is reported alongside for power."""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats as S

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from smartqos_dl import config as C  # noqa: E402

MAIN = ["classical", "dl:D_pure_rgb_full", "hybrid"]
ABL = ["dl:D_pure_rgb", "dl:A1_y_plain", "dl:A3_y_cond_grid", "dl:A4_y_cond_grid_ssim", "dl:H_core", "dl:A5_ycc_cond_grid_ssim"]
TARGETS = [0.70, 0.75, 0.80, 0.85, 0.90, 0.95]


def holm(p):
    p = np.asarray(p, float); m = len(p); adj = np.empty(m); run = 0.0
    for k, i in enumerate(np.argsort(p)):
        run = max(run, (m - k) * p[i]); adj[i] = min(1.0, run)
    return adj


def ci95(x):
    x = np.asarray(x, float); n = len(x); m = x.mean()
    h = S.t.ppf(0.975, n - 1) * x.std(ddof=1) / np.sqrt(n) if n > 1 else np.nan
    return m, m - h, m + h


def deltas(df, method, metric="ssim", cells=None):
    b = df[df.method == "none"].set_index(["image", "q", "r"])[metric]
    m = df[df.method == method].set_index(["image", "q", "r"])[metric]
    d = (m - b).dropna().rename("d").reset_index()
    if cells is not None:
        d = d[d.apply(lambda row: (row.q, row.r) in cells, axis=1)]
    return d


def frontier_bpp(points, s):
    """Cheapest bpp reaching SSIM s on the Pareto staircase, log-linear between points."""
    pts = sorted(points)
    pareto, best = [], -1.0
    for b, q in pts:
        if q > best:
            pareto.append((b, q)); best = q
    if s > pareto[-1][1] or s < pareto[0][1]:
        return None
    for (b0, q0), (b1, q1) in zip(pareto[:-1], pareto[1:]):
        if q0 <= s <= q1:
            t = (s - q0) / (q1 - q0) if q1 > q0 else 0.0
            return float(np.exp(np.log(b0) + t * (np.log(b1) - np.log(b0))))
    return pareto[0][0]


def main():
    df = pd.read_csv(C.OUT / "eval_results.csv")
    out = C.OUT / "results"; out.mkdir(parents=True, exist_ok=True)
    grid = {(q, r) for q in C.GRID_Q for r in C.GRID_R}
    summ = {"n_rows": len(df)}
    rows = []
    for sname, imgs in [("test", C.KODAK_TEST), ("test+extra", C.KODAK_TEST + C.KODAK_EXTRA)]:
        sub = df[df.image.isin(imgs)]
        fam = []
        for m in MAIN + ABL:
            d = deltas(sub, m, "ssim", grid); dp = deltas(sub, m, "psnr", grid)
            if d.empty:
                continue
            per = d.groupby("image").d.mean()
            mean, lo, hi = ci95(per)
            p1 = S.wilcoxon(per, alternative="greater", method="exact").pvalue if len(per) > 1 else np.nan
            rows.append(dict(set=sname, method=m, n_images=len(per), dssim=mean, ci_lo=lo, ci_hi=hi, p_one_sided=p1,
                             dpsnr=dp.groupby("image").d.mean().mean(), harm_rate=float((d.d < -1e-4).mean()),
                             worst_cell=float(d.d.min()), best_cell=float(d.d.max())))
            fam.append(len(rows) - 1)
        main_idx = [i for i in fam if rows[i]["method"] in MAIN]
        for i, a in zip(main_idx, holm([rows[i]["p_one_sided"] for i in main_idx])):
            rows[i]["p_holm"] = a
        abl_idx = [i for i in fam if rows[i]["method"] in ABL]
        for i, a in zip(abl_idx, holm([rows[i]["p_one_sided"] for i in abl_idx])):
            rows[i]["p_holm"] = a
    tab = pd.DataFrame(rows); tab.to_csv(out / "gains_vs_baseline.csv", index=False)
    # pairwise method comparisons (two-sided)
    pw = []
    for sname, imgs in [("test", C.KODAK_TEST), ("test+extra", C.KODAK_TEST + C.KODAK_EXTRA)]:
        sub = df[df.image.isin(imgs)]
        per = {m: deltas(sub, m, "ssim", grid).groupby("image").d.mean() for m in MAIN}
        pairs = [("hybrid", "classical"), ("hybrid", "dl:D_pure_rgb_full"), ("dl:D_pure_rgb_full", "classical")]
        ps = []
        for a, b in pairs:
            diff = (per[a] - per[b]).dropna()
            p = S.wilcoxon(diff, alternative="two-sided", method="exact").pvalue
            m_, lo, hi = ci95(diff)
            pw.append(dict(set=sname, a=a, b=b, mean_diff=m_, ci_lo=lo, ci_hi=hi, p_two_sided=p,
                           a_wins=int((diff > 0).sum()), n=len(diff)))
            ps.append(p)
        for k, a in zip(range(len(pw) - 3, len(pw)), holm(ps)):
            pw[k]["p_holm"] = a
    pd.DataFrame(pw).to_csv(out / "pairwise.csv", index=False)
    # DnCNN-3 on its 8 cells (6 test images), all main methods on the same cells
    dn_cells = set(map(tuple, df[df.method == "dncnn3"][["q", "r"]].drop_duplicates().values.tolist()))
    dn = []
    for m in MAIN + ["dncnn3"]:
        d = deltas(df[df.image.isin(C.KODAK_TEST)], m, "ssim", dn_cells)
        per = d.groupby("image").d.mean()
        dn.append(dict(method=m, dssim=per.mean(), n_cells=len(d), harm_rate=float((d.d < -1e-4).mean())))
    pd.DataFrame(dn).to_csv(out / "dncnn3_cells.csv", index=False)
    # runtime: median ms per call, by r
    rt = df.groupby(["method", "r"]).ms.median().unstack().round(1)
    rt.to_csv(out / "runtime_ms.csv")
    # rate savings at equal SSIM along each image's frontier (56 cells)
    sav = []
    for m in MAIN:
        for i in C.KODAK_TEST + C.KODAK_EXTRA:
            bpts = df[(df.image == i) & (df.method == "none")][["bpp", "ssim"]].values.tolist()
            mpts = df[(df.image == i) & (df.method == m)][["bpp", "ssim"]].values.tolist()
            for s in TARGETS:
                b0, b1 = frontier_bpp(bpts, s), frontier_bpp(mpts, s)
                if b0 and b1:
                    sav.append(dict(method=m, image=i, set="test" if i in C.KODAK_TEST else "extra",
                                    target=s, bpp_base=b0, bpp_method=b1, saving=1 - b1 / b0))
    sv = pd.DataFrame(sav); sv.to_csv(out / "rate_savings.csv", index=False)
    summ["rate_saving_mean"] = sv.groupby("method").saving.mean().to_dict()
    summ["rate_saving_by_target"] = sv.groupby(["method", "target"]).saving.mean().unstack().round(4).to_dict()
    json.dump(summ, open(out / "summary.json", "w"), indent=1, default=float)
    pd.set_option("display.width", 220)
    print(tab.round(4).to_string()); print(pd.DataFrame(pw).round(4).to_string())
    print(pd.DataFrame(dn).round(4).to_string()); print(rt.to_string())
    print(sv.groupby(["method", "target"]).saving.mean().unstack().round(3).to_string())


if __name__ == "__main__":
    main()
