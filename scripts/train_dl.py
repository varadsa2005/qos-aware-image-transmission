"""Deep-learning experiments (all on NON-Kodak data; Kodak is never seen here).

  python scripts/train_dl.py bank      # build the patch bank from the transmitter pipeline
  python scripts/train_dl.py search    # successive halving: quality vs MACs, 6 architectures
  python scripts/train_dl.py run NAME  # full 3000-step run for one ablation config
"""
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from smartqos_dl import config as C, data as Dt, nets, train as T  # noqa: E402

TOTAL = 3000       # search schedule; the chosen model is continued to 3000 steps
ABL_STEPS = 1500   # every ablation run gets the same budget
BANK = C.OUT / "bank.npz"
SEARCH = {  # all: luma, (q,r) conditioning, grid phase, L1+SSIM loss; s=1 (unshuffle trained too slowly)
    "D4-C16": dict(s=1, D=4, C=16), "D6-C16": dict(s=1, D=6, C=16),
    "D5-C24": dict(s=1, D=5, C=24), "D7-C24": dict(s=1, D=7, C=24),
}
# Ablation ladder; ARCH is filled in from the search result.
ABLATIONS = {
    "D_pure_rgb": dict(mode="rgb", cond=False, grid=False, lam=0.0),   # standard DL baseline
    "A1_y_plain": dict(mode="y", cond=False, grid=False, lam=0.0),
    "A3_y_cond_grid": dict(mode="y", cond=True, grid=True, lam=0.0),
    "A4_y_cond_grid_ssim": dict(mode="y", cond=True, grid=True, lam=0.84),  # hybrid core
    "A5_ycc_cond_grid_ssim": dict(mode="ycc", cond=True, grid=True, lam=0.84),
}


def load_bank():
    z = np.load(BANK)
    return Dt.Bank(z["inp"], z["tgt"], z["meta"])


def prepared_val():
    _, val_files = Dt.split_pool()
    return T.prepare_val(Dt.val_cases(val_files))


def cmd_bank():
    if BANK.exists():
        print("skip bank"); return
    train_files, val_files = Dt.split_pool()
    t = time.time()
    b = Dt.build_bank(train_files, P_=64, K=12, M=8, seed=C.MASTER_SEED)
    BANK.parent.mkdir(parents=True, exist_ok=True)
    np.savez(BANK, inp=b.inp, tgt=b.tgt, meta=b.meta)
    info = dict(n_train_images=len(train_files), n_val_images=len(val_files), patches=int(len(b.inp)),
                q_mean=float(b.meta[:, 0].mean()), r_eq_1=float((b.meta[:, 1] == 1).mean()),
                sec=round(time.time() - t, 1), train_files=[Path(f).parent.name + "/" + Path(f).name for f in train_files],
                val_files=[Path(f).parent.name + "/" + Path(f).name for f in val_files])
    json.dump(info, open(C.OUT / "bank_info.json", "w"), indent=1)
    print({k: v for k, v in info.items() if not k.endswith("files")})


def cmd_search():
    if (C.CKPT / "H_core.npz").exists():
        print("skip search"); return
    bank, val = load_bank(), prepared_val()
    C.CKPT.mkdir(parents=True, exist_ok=True)
    state, res = {}, []
    logf = open(C.OUT / "logs" / "search_train.jsonl", "a")
    rounds = [(0, 600, list(SEARCH)), (600, 900, None)]
    for start, steps, names in rounds:
        if names is None:  # keep the best half by validation gain
            ranked = sorted(state, key=lambda n: -state[n]["val"])
            names = ranked[: len(ranked) // 2]
        for n in names:
            cfg = dict(mode="y", cond=True, grid=True, **SEARCH[n])
            p, o = (state[n]["params"], state[n]["opt"]) if n in state else (None, None)
            logf.write(json.dumps({"config": n, "start": start}) + "\n")
            p, o, sec = T.train(cfg, bank, steps, lam=0.84, seed=C.MASTER_SEED, params=p, opt=o,
                                start_step=start, total_steps=TOTAL, logf=logf)
            v = T.validate(p, cfg, val)
            state[n] = dict(params=p, opt=o, val=v)
            row = dict(config=n, steps=start + steps, val_dssim=v, train_sec=round(sec, 1),
                       params=nets.count_params(p), macs_per_px=nets.macs_per_pixel(cfg))
            res.append(row)
            print(row, flush=True)
            T.save(C.CKPT / f"search_{n}_{start + steps}.npz", p, cfg, dict(lam=0.84, steps=start + steps))
    json.dump(res, open(C.OUT / "search_results.json", "w"), indent=1)
    # Requirement 9: cheapest finalist whose validation gain is within 10% of the best finalist.
    fin = [r for r in res if r["steps"] == 1500]
    best = max(r["val_dssim"] for r in fin)
    ok = [r for r in fin if r["val_dssim"] >= 0.9 * best]
    pick = min(ok, key=lambda r: r["macs_per_px"])["config"]
    json.dump(dict(config=pick, arch=SEARCH[pick], rule="cheapest finalist within 10% of best val gain",
                   best_val=best), open(C.OUT / "chosen_arch.json", "w"), indent=1)
    print("chosen", pick, flush=True)
    cfg = dict(mode="y", cond=True, grid=True, **SEARCH[pick])
    p, o, sec = T.train(cfg, bank, TOTAL - 1500, lam=0.84, seed=C.MASTER_SEED, params=state[pick]["params"],
                        opt=state[pick]["opt"], start_step=1500, total_steps=TOTAL, logf=logf)
    v = T.validate(p, cfg, val)
    T.save(C.CKPT / "H_core.npz", p, cfg, dict(lam=0.84, steps=TOTAL, val_dssim=v))
    print(dict(config="H_core", arch=pick, steps=TOTAL, val_dssim=v), flush=True)


def cmd_hcore():
    """Apply the search rule to the completed equal-budget round and train the pick to 3000 steps."""
    if (C.CKPT / "H_core.npz").exists():
        print("skip hcore"); return
    import ast
    res = [ast.literal_eval(l) for l in open(C.OUT / "logs" / "search.log") if l.startswith("{'config'")]
    json.dump(res, open(C.OUT / "search_results.json", "w"), indent=1)
    best = max(r["val_dssim"] for r in res)
    pick = min([r for r in res if r["val_dssim"] >= 0.9 * best], key=lambda r: r["macs_per_px"])["config"]
    json.dump(dict(config=pick, arch=SEARCH[pick], best_val=best,
                   rule="cheapest config within 10% of the best validation gain at an equal 600-step budget"),
              open(C.OUT / "chosen_arch.json", "w"), indent=1)
    cfg = dict(mode="y", cond=True, grid=True, **SEARCH[pick])
    p, _, _ = T.load(C.CKPT / f"search_{pick}_600.npz")
    bank, val = load_bank(), prepared_val()
    logf = open(C.OUT / "logs" / "hcore_train.jsonl", "w")
    p, o, sec = T.train(cfg, bank, TOTAL - 600, lam=0.84, seed=C.MASTER_SEED, params=p, start_step=600,
                        total_steps=TOTAL, logf=logf)
    v = T.validate(p, cfg, val)
    T.save(C.CKPT / "H_core.npz", p, cfg, dict(lam=0.84, steps=TOTAL, val_dssim=v, train_sec=sec,
                                                 note="continued from the 600-step search checkpoint, fresh Adam state"))
    print(dict(config="H_core", arch=pick, steps=TOTAL, val_dssim=v, train_sec=round(sec, 1)), flush=True)


def cmd_full():
    """Pure-DL baseline at the SAME size and budget as the hybrid's network (fair comparison)."""
    name = "D_pure_rgb_full"
    if (C.CKPT / f"{name}.npz").exists():
        print("skip", name); return
    arch = json.load(open(C.OUT / "chosen_arch.json"))["arch"]
    cfg = dict(mode="rgb", cond=False, grid=False, **arch)
    bank, val = load_bank(), prepared_val()
    logf = open(C.OUT / "logs" / f"train_{name}.jsonl", "w")
    p, o, sec = T.train(cfg, bank, TOTAL, lam=0.0, seed=C.MASTER_SEED, total_steps=TOTAL, logf=logf)
    v = T.validate(p, cfg, val)
    T.save(C.CKPT / f"{name}.npz", p, cfg, dict(lam=0.0, steps=TOTAL, val_dssim=v, train_sec=sec))
    row = dict(config=name, val_dssim=v, train_sec=round(sec, 1), params=nets.count_params(p),
               macs_per_px=nets.macs_per_pixel(cfg), **cfg, lam=0.0)
    with open(C.OUT / "ablation_results.jsonl", "a") as f:
        f.write(json.dumps(row) + "\n")
    print(row, flush=True)


def cmd_run(name, arch):
    if (C.CKPT / f"{name}.npz").exists():
        print("skip", name); return
    bank, val = load_bank(), prepared_val()
    spec = dict(ABLATIONS[name])
    lam = spec.pop("lam")
    cfg = dict(**spec, **arch)
    logf = open(C.OUT / "logs" / f"train_{name}.jsonl", "w")
    p, o, sec = T.train(cfg, bank, ABL_STEPS, lam=lam, seed=C.MASTER_SEED, total_steps=ABL_STEPS, logf=logf)
    v = T.validate(p, cfg, val)
    T.save(C.CKPT / f"{name}.npz", p, cfg, dict(lam=lam, steps=ABL_STEPS, val_dssim=v, train_sec=sec))
    row = dict(config=name, val_dssim=v, train_sec=round(sec, 1), params=nets.count_params(p),
               macs_per_px=nets.macs_per_pixel(cfg), **cfg, lam=lam)
    with open(C.OUT / "ablation_results.jsonl", "a") as f:
        f.write(json.dumps(row) + "\n")
    print(row, flush=True)


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "bank":
        cmd_bank()
    elif cmd == "search":
        cmd_search()
    elif cmd == "full":
        cmd_full()
    elif cmd == "hcore":
        cmd_hcore()
    elif cmd == "ablations":
        arch = dict(s=1, D=4, C=16)  # fixed small scale: isolates each ingredient at low cost
        for name in ABLATIONS:
            cmd_run(name, arch)
