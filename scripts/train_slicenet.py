"""Train SliceNet (loss-aware repair, contribution C1) and its mask-free control on the project's training
images, with slice losses simulated by the project's own sender (restart-marker JPEG, lost slices grey-filled,
linear concealment).  Held-out non-Kodak images give the validation gain.

    python scripts/train_slicenet.py            # both networks, about 20 minutes on 2 cores
Writes outputs/checkpoints/slicenet.npz, slicenet_nomask.npz and outputs/slicenet/training.json."""
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from smartqos_dl import config as C, conceal as K, data as Dt, pipeline as P, slicenet as S  # noqa: E402

STEPS, BATCH = 4000, 16


def val_cases(files, seed=C.MASTER_SEED):
    """Fixed (image, q, r, k, loss pattern) cases on held-out images."""
    rng = np.random.default_rng(seed + 5)
    cases = []
    for f in files:
        img = P.load_rgb(f)
        for q, r, k in ((20, 0.5, 1), (40, 1.0, 1), (60, 0.75, 2), (30, 1.0, 2), (75, 0.6, 1), (50, 1.0, 4)):
            small, base, aux, lost = S.degrade(img, q, r, k, lambda n: S.sample_loss(n, rng))
            if lost.any():
                cases.append((small, base, aux, lost, q))
    return cases


def validate(params, cfg, cases):
    """Mean SSIM at the decoded resolution against the pre-JPEG image: linear concealment, and the network."""
    lin, net = [], []
    for small, base, aux, lost, q in cases:
        out = P.to_uint8(P.ycc2rgb(S.apply_image(params, cfg, aux, q)))
        if not cfg["mask_free"]:
            fixed = base.copy()
            fixed[lost] = out[lost]
            out = fixed
        lin.append(P.ssim_rgb_fast(small, base))
        net.append(P.ssim_rgb_fast(small, out))
    return float(np.mean(lin)), float(np.mean(net))


def receiver_cost(params, cfg, cases):
    """CPU milliseconds per megapixel of decoded image: linear concealment, and SliceNet on top of it."""
    small, base, aux, lost, q = max(cases, key=lambda c: c[0].shape[0] * c[0].shape[1])
    mp = small.shape[0] * small.shape[1] / 1e6
    dec = base.copy()
    S.apply_image(params, cfg, aux, q)                                   # compile
    t0 = time.process_time()
    for _ in range(5):
        K.conceal_linear(dec, lost, return_aux=True)
    t1 = time.process_time()
    for _ in range(5):
        S.apply_image(params, cfg, aux, q)
    t2 = time.process_time()
    return dict(conceal_per_mp=(t1 - t0) / 5 * 1000 / mp, slicenet_per_mp=(t2 - t1) / 5 * 1000 / mp)


def main():
    out = C.OUT / "slicenet"
    out.mkdir(parents=True, exist_ok=True)
    C.CKPT.mkdir(parents=True, exist_ok=True)
    train_files, val_files = Dt.split_pool()
    t0 = time.time()
    bank = S.build_bank(train_files, per_image=30, per_draw=4, seed=C.MASTER_SEED)
    print(f"bank: {len(bank[0])} patches from {len(train_files)} images in {time.time() - t0:.0f} s", flush=True)
    cases = val_cases(val_files)
    report = dict(train_images=len(train_files), val_images=len(val_files), patches=int(len(bank[0])),
                  val_cases=len(cases), steps=STEPS, batch=BATCH)
    for name, mask_free in (("slicenet", False), ("slicenet_nomask", True)):
        cfg = {**S.CFG, "mask_free": mask_free}
        print(f"training {name}", flush=True)
        params, sec = S.train(cfg, bank, steps=STEPS, batch=BATCH, seed=C.MASTER_SEED, log=lambda m: print(m, flush=True))
        lin, net = validate(params, cfg, cases)
        S.save(C.CKPT / f"{name}.npz", params, cfg, dict(steps=STEPS, val_ssim_linear=lin, val_ssim=net, train_sec=sec))
        report[name] = dict(parameters=S.count_params(params), val_ssim_linear=lin, val_ssim=net,
                            val_gain=net - lin, train_sec=round(sec, 1))
        print(f"{name}: validation SSIM {lin:.4f} (linear) -> {net:.4f} ({net - lin:+.4f}), {sec:.0f} s", flush=True)
        if not mask_free:
            report["cost_ms_per_mp"] = receiver_cost(params, cfg, cases)
    json.dump(report, open(out / "training.json", "w"), indent=1)


if __name__ == "__main__":
    main()
