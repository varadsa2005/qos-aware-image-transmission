"""Training and inference for QRNet (JAX).

Loss (Zhao et al., IEEE TCI 2017 style mix; SSIM as in Wang et al. 2004):
    L = (1 - lam) * |y_hat - y|_1 + lam * (1 - SSIM_7x7(y_hat, y)),  lam = 0.84
    lam = 0 gives the plain L1 baseline.
Optimiser: Adam (b1=0.9, b2=0.999, eps=1e-8), linear warm-up then cosine decay,
global-norm gradient clipping at 1.0, He init, zero-init residual head.
"""
from __future__ import annotations

import json
import math
import time
from functools import lru_cache

import cv2
import jax
import jax.numpy as jnp
import numpy as np

from . import data as Dt, nets, pipeline as P


# ------------------------------------------------------------- optimiser
def adam_init(params):
    z = jax.tree_util.tree_map(jnp.zeros_like, params)
    return {"m": z, "v": jax.tree_util.tree_map(jnp.zeros_like, params), "t": jnp.zeros((), jnp.int32)}


def adam_update(params, grads, st, lr, b1=0.9, b2=0.999, eps=1e-8):
    t = st["t"] + 1
    m = jax.tree_util.tree_map(lambda m, g: b1 * m + (1 - b1) * g, st["m"], grads)
    v = jax.tree_util.tree_map(lambda v, g: b2 * v + (1 - b2) * g * g, st["v"], grads)
    c1, c2 = 1 - b1 ** t, 1 - b2 ** t
    params = jax.tree_util.tree_map(lambda p, m, v: p - lr * (m / c1) / (jnp.sqrt(v / c2) + eps), params, m, v)
    return params, {"m": m, "v": v, "t": t}


def clip_global(grads, max_norm=1.0):
    leaves = jax.tree_util.tree_leaves(grads)
    norm = jnp.sqrt(sum(jnp.sum(g * g) for g in leaves))
    scale = jnp.minimum(1.0, max_norm / (norm + 1e-12))
    return jax.tree_util.tree_map(lambda g: g * scale, grads), norm


def lr_at(step, total, lr_max=1e-3, lr_min=1e-5, warm=100):
    if step < warm:
        return lr_max * (step + 1) / warm
    p = (step - warm) / max(1, total - warm)
    return lr_min + 0.5 * (lr_max - lr_min) * (1 + math.cos(math.pi * p))


# ------------------------------------------------------------------ loss
def make_loss(cfg, lam):
    mode = cfg["mode"]

    def loss(params, x, base, tgt):
        out = nets.qrnet_apply(params, x, base, cfg)
        l1 = jnp.mean(jnp.abs(out - tgt))
        if lam <= 0:
            return l1
        if mode == "ycc":  # score SSIM on RGB, the space f1 is measured in
            o, t = nets.ycc01_to_rgb01(out), nets.ycc01_to_rgb01(tgt)
        else:
            o, t = out, tgt
        ssim = jnp.mean(nets.ssim_map(o, t))
        return (1 - lam) * l1 + lam * (1 - ssim)

    return loss


def train(cfg, bank, steps, batch=16, lam=0.84, seed=0, lr_max=1e-3, params=None, opt=None,
          start_step=0, total_steps=None, log_every=250, logf=None):
    total_steps = total_steps or steps
    rng = np.random.default_rng(seed + 12345 + start_step)
    params = params if params is not None else nets.init_qrnet(cfg, seed)
    params = jax.tree_util.tree_map(jnp.asarray, params)
    opt = opt if opt is not None else adam_init(params)
    lossf = make_loss(cfg, lam)

    @jax.jit
    def step_fn(params, opt, x, base, tgt, lr):
        l, g = jax.value_and_grad(lossf)(params, x, base, tgt)
        g, gn = clip_global(g, 1.0)
        params, opt = adam_update(params, g, opt, lr)
        return params, opt, l, gn

    N = len(bank.inp)
    t0, run = time.time(), []
    for k in range(start_step, start_step + steps):
        idx = rng.integers(0, N, batch)
        x, base, tgt = Dt.make_batch(bank, idx, cfg, rng)
        params, opt, l, gn = step_fn(params, opt, x, base, tgt, lr_at(k, total_steps, lr_max))
        run.append(float(l))
        if (k + 1) % log_every == 0:
            msg = dict(step=k + 1, loss=float(np.mean(run[-log_every:])), grad_norm=float(gn),
                       lr=lr_at(k, total_steps, lr_max), sec=round(time.time() - t0, 1))
            if logf:
                logf.write(json.dumps(msg) + "\n"); logf.flush()
    return params, opt, time.time() - t0


# ------------------------------------------------------------- inference
def _key(cfg):
    return tuple(sorted(cfg.items()))


@lru_cache(maxsize=None)
def _jitted(key):
    cfg = dict(key)
    s = cfg["s"]

    def f(p, img, q, r, sx, sy):
        H, W = img.shape[:2]
        maps = nets.cond_maps(H, W, q, r, sx, sy, 0.0, 0.0, cfg, xp=jnp)
        x = jnp.concatenate([img, maps], -1)
        ph, pw = (-H) % s, (-W) % s
        if ph or pw:
            x = jnp.pad(x, ((0, ph), (0, pw), (0, 0)), mode="reflect")
            b = jnp.pad(img, ((0, ph), (0, pw), (0, 0)), mode="reflect")
        else:
            b = img
        return nets.qrnet_apply(p, x[None], b[None], cfg)[0, :H, :W]

    return jax.jit(f)


def restore_ycc(params, cfg, dec_rgb, q, r, out_size, return_base=False):
    """Full image: decoded RGB (uint8, low-res) -> restored float32 YCbCr (0-255)
    at out_size.  For mode 'y' the chroma is the cubic-upscaled decoded chroma.
    return_base=True also returns the cubic-upscaled YCbCr the network corrected."""
    W, H = out_size
    up = P.upscale(dec_rgb.astype(np.float32), (W, H), "cubic")
    sx, sy = dec_rgb.shape[1] / W, dec_rgb.shape[0] / H
    ycc = P.rgb2ycc(up)
    if cfg["mode"] == "y":
        img = ycc[..., :1] / 255.0
    elif cfg["mode"] == "ycc":
        img = ycc / 255.0
    else:
        img = up / 255.0
    out = np.asarray(_jitted(_key(cfg))(params, img.astype(np.float32), float(q), float(r), float(sx), float(sy)))
    base = ycc.copy() if return_base else None
    if cfg["mode"] == "y":
        ycc[..., 0] = out[..., 0] * 255.0
        res = ycc
    elif cfg["mode"] == "ycc":
        res = out * 255.0
    else:
        res = P.rgb2ycc(np.clip(out, 0, 1) * 255.0)
    return (res, base) if return_base else res


def validate(params, cfg, prepared):
    """prepared: list of (img, q, r, dec, ssim_base). Returns mean SSIM gain (RGB)."""
    gains = []
    for img, q, r, dec, s0 in prepared:
        H, W = img.shape[:2]
        out = P.to_uint8(P.ycc2rgb(restore_ycc(params, cfg, dec, q, r, (W, H))))
        gains.append(P.ssim_rgb_fast(img, out) - s0)
    return float(np.mean(gains))


def prepare_val(cases):
    prep = []
    for img, q, r in cases:
        H, W = img.shape[:2]
        _, dec = P.transmit(img, q, r)
        prep.append((img, q, r, dec, P.ssim_rgb_fast(img, P.restore_baseline(dec, (W, H)))))
    return prep


def time_inference(params, cfg, n=5, size=(768, 512)) -> float:
    """Median ms for one 768x512 image, end-to-end restore_ycc (includes upscale + maps)."""
    W, H = size
    dec = (np.random.default_rng(0).random((H // 2, W // 2, 3)) * 255).astype(np.uint8)
    restore_ycc(params, cfg, dec, 30, 0.5, (W, H))  # compile
    ts = []
    for _ in range(n):
        t = time.perf_counter()
        restore_ycc(params, cfg, dec, 30, 0.5, (W, H))
        ts.append((time.perf_counter() - t) * 1e3)
    return float(np.median(ts))


def save(path, params, cfg, extra=None):
    flat = {}
    for k, (w, b) in enumerate(params):
        flat[f"w{k}"] = np.asarray(w)
        flat[f"b{k}"] = np.asarray(b)
    flat["cfg"] = np.frombuffer(json.dumps({**cfg, **(extra or {})}).encode(), np.uint8)
    np.savez(path, **flat)


def load(path):
    z = np.load(path)
    meta = json.loads(bytes(z["cfg"]).decode())
    n = len([k for k in z.files if k.startswith("w")])
    params = [(z[f"w{k}"], z[f"b{k}"]) for k in range(n)]
    cfg = {k: meta[k] for k in ("mode", "cond", "grid", "s", "D", "C")}
    return params, cfg, meta
