"""Stage 2 of the lambda study: retrain the FINAL network (6 x 16, 3,000 steps, from scratch) with
the lambda chosen on validation, re-tune its post-processing on the 10 tuning images, and compare
the resulting hybrid with the current one (lambda = 0.84) on the 14 held-out images."""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from smartqos_dl import config as C, enhance as E, pipeline as P, train as T  # noqa: E402
import train_dl as TD  # noqa: E402
import tune_hybrid  # noqa: E402
from stats import frontier_bpp, TARGETS  # noqa: E402
from evaluate import EVAL_Q, EVAL_R  # noqa: E402


def main():
    out = C.OUT / "lambda"
    lam = json.load(open(out / "lambda_summary.json"))["selected_lambda"]
    name, tag = f"H_core_lam{lam:.1f}", f"_lam{lam:.1f}"
    cfg = dict(mode="y", cond=True, grid=True, **json.load(open(C.OUT / "chosen_arch.json"))["arch"])
    if not (C.CKPT / f"{name}.npz").exists():      # trained in 500-step chunks so a restart can resume
        bank, val = TD.load_bank(), TD.prepared_val()
        part = C.CKPT / f"{name}_part.npz"
        p, start, tot = None, 0, 0.0
        if part.exists():
            p, _, m = T.load(part)
            start, tot = int(m["steps"]), float(m.get("train_sec", 0.0))
        while start < TD.TOTAL:
            n = min(500, TD.TOTAL - start)
            p, _, sec = T.train(cfg, bank, n, lam=lam, seed=C.MASTER_SEED, params=p, start_step=start,
                                total_steps=TD.TOTAL)
            start, tot = start + n, tot + sec
            T.save(part, p, cfg, dict(lam=lam, steps=start, train_sec=tot))
            print(f"  {start} steps", flush=True)
        v = T.validate(p, cfg, val)
        T.save(C.CKPT / f"{name}.npz", p, cfg, dict(lam=lam, steps=TD.TOTAL, val_dssim=v, train_sec=tot))
        print(f"{name}: validation SSIM gain {v:+.5f} ({tot:.0f}s)", flush=True)
    if not (C.OUT / "tuning" / f"hybrid_params{tag}.json").exists():
        tune_hybrid.main(name, tag)
    params, cfg, meta = T.load(C.CKPT / f"{name}.npz")
    hp = json.load(open(C.OUT / "tuning" / f"hybrid_params{tag}.json"))
    ev = pd.read_csv(C.OUT / "eval_results.csv")
    base = ev[ev.method == "none"].set_index(["image", "q", "r"])
    rows = []
    for i in C.KODAK_TEST + C.KODAK_EXTRA:
        img = P.load_rgb(C.kodak_path(i))
        H, W = img.shape[:2]
        for r in EVAL_R:
            for q in EVAL_Q:
                data, dec = P.transmit(img, q, r)
                ycc, b = T.restore_ycc(params, cfg, dec, q, r, (W, H), return_base=True)
                raw = P.to_uint8(P.ycc2rgb(ycc))
                hyb = E.hybrid_post(ycc, b[..., 0], hp[f"{C.q_bucket(q)}_{C.r_bucket(r)}"])
                rows.append(dict(image=i, q=q, r=r, bpp=P.bpp(len(data), W, H), grid=(q in C.GRID_Q and r in C.GRID_R),
                                 raw_ssim=P.ssim_rgb_fast(img, raw), ssim=P.ssim_rgb_fast(img, hyb), psnr=P.psnr(img, hyb)))
        print("tested image", i, flush=True)
    new = pd.DataFrame(rows)
    new.to_csv(out / f"final{tag}_eval.csv", index=False)
    old = ev[ev.method == "hybrid"].set_index(["image", "q", "r"])
    oldraw = ev[ev.method == "dl:H_core"].set_index(["image", "q", "r"])
    g = new[new.grid].set_index(["image", "q", "r"])
    d_new = (g.ssim - base.ssim.reindex(g.index)).groupby("image").mean()
    d_old = (old.ssim.reindex(g.index) - base.ssim.reindex(g.index)).groupby("image").mean()
    raw_new = (g.raw_ssim - base.ssim.reindex(g.index)).groupby("image").mean()
    raw_old = (oldraw.ssim.reindex(g.index) - base.ssim.reindex(g.index)).groupby("image").mean()
    harm = float(((g.ssim - base.ssim.reindex(g.index)) < -1e-4).mean())
    sav = []
    for i in C.KODAK_TEST + C.KODAK_EXTRA:
        bp = ev[(ev.image == i) & (ev.method == "none")][["bpp", "ssim"]].values.tolist()
        hp_ = new[new.image == i][["bpp", "ssim"]].values.tolist()
        op = ev[(ev.image == i) & (ev.method == "hybrid")][["bpp", "ssim"]].values.tolist()
        for s in TARGETS:
            b0, b1, b2 = frontier_bpp(bp, s), frontier_bpp(hp_, s), frontier_bpp(op, s)
            if b0 and b1 and b2:
                sav.append(dict(new=1 - b1 / b0, old=1 - b2 / b0))
    sav = pd.DataFrame(sav)
    res = dict(selected_lambda=lam, new_val_dssim=meta.get("val_dssim"),
               raw_network_test_dssim=dict(new=float(raw_new.mean()), old_lam084=float(raw_old.mean())),
               hybrid_test_dssim=dict(new=float(d_new.mean()), old_lam084=float(d_old.mean())),
               new_minus_old=float((d_new - d_old).mean()), new_better_on=int(((d_new - d_old) > 0).sum()),
               wilcoxon_p=float(wilcoxon(d_new - d_old).pvalue), new_harm_rate=harm,
               bits_saved=dict(new=float(sav.new.mean()), old_lam084=float(sav.old.mean())),
               new_dpsnr=float((g.psnr - base.psnr.reindex(g.index)).groupby("image").mean().mean()))
    json.dump(res, open(out / f"final{tag}_summary.json", "w"), indent=1)
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
