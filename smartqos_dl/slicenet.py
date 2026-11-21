"""SliceNet: loss-aware repair of lost JPEG slices (contribution C1).  Model, training data and training (JAX).

Input at the decoded resolution: the linearly concealed YCbCr image, the loss mask, the valid rows above and
below each lost band (replicated through the band), the position inside the band, the band height and q.
Output: a YCbCr residual, multiplied by the mask.  Pixel-unshuffle by 4 gives a 49-pixel receptive field at
low cost.  The last layer starts at zero, so an untrained SliceNet is exactly linear concealment.

The mask-free variant (H1's control) gets only the concealed image and q, and its residual is not gated.
"""
from __future__ import annotations

import json
import math
import time

import cv2
import jax
import jax.numpy as jnp
import numpy as np

from . import conceal as K, config as C, jpegslices as J, nets, pipeline as P, train as T

CFG = dict(s=4, D=6, C=32, mask_free=False)
_M = jnp.array([[0.299, 0.587, 0.114], [-0.168736, -0.331264, 0.5], [0.5, -0.418688, -0.081312]], jnp.float32)
_MINV = jnp.linalg.inv(_M)
_OFF = jnp.array([0.0, 128.0 / 255.0, 128.0 / 255.0], jnp.float32)


def in_channels(cfg) -> int:
    return 4 if cfg["mask_free"] else K.AUX + 1


def init(cfg, seed=0):
    rng = np.random.default_rng(seed)
    s, D, Cw = cfg["s"], cfg["D"], cfg["C"]
    chans = [in_channels(cfg) * s * s] + [Cw] * (D - 1) + [3 * s * s]
    params = []
    for k, (a, b) in enumerate(zip(chans[:-1], chans[1:])):
        if k == D - 1:
            w = np.zeros((3, 3, a, b), np.float32)
        else:
            w = rng.normal(0.0, math.sqrt(2.0 / (9 * a)), (3, 3, a, b)).astype(np.float32)
        params.append((w, np.zeros((b,), np.float32)))
    return params


def apply(params, x, cfg):
    """x: (N, H, W, in_channels) in [0, 1]; H and W multiples of s.  Returns repaired YCbCr in [0, 1]."""
    s = cfg["s"]
    z = nets.pixel_unshuffle(x, s)
    last = len(params) - 1
    for k, (w, b) in enumerate(params):
        z = nets.conv(z, w, b)
        if k < last:
            z = jax.nn.relu(z)
    res = nets.pixel_shuffle(z, s)
    if cfg["mask_free"]:
        return x[..., :3] + res
    return x[..., :3] + res * x[..., 3:4]


_jit_cache = {}


def apply_image(params, cfg, aux: np.ndarray, q: float) -> np.ndarray:
    """Full image: (H, W, 12) planes from conceal_linear -> repaired float32 YCbCr (0-255).  The image is padded
    to a multiple of 32 so that few distinct shapes are compiled."""
    H, W = aux.shape[:2]
    x = K.net_input(aux, q, cfg["mask_free"])
    ph, pw = (-H) % 32, (-W) % 32
    if ph or pw:
        x = np.pad(x, ((0, ph), (0, pw), (0, 0)), mode="edge")
    key = (cfg["s"], cfg["D"], cfg["C"], cfg["mask_free"])
    if key not in _jit_cache:
        c = dict(cfg)
        _jit_cache[key] = jax.jit(lambda p, xx: apply(p, xx, c))
    out = np.asarray(_jit_cache[key](params, jnp.asarray(x[None])))[0, :H, :W]
    return out * 255.0


# ------------------------------------------------------------------------------------ training data
def sample_loss(n: int, rng) -> np.ndarray:
    """have[] for n slices: independent losses, or the tail of the spread order (what a deadline removes)."""
    have = np.ones(n, bool)
    if n < 2:
        return have
    if rng.random() < 0.5:
        have = rng.random(n) >= rng.uniform(0.05, 0.3)
    else:
        cut = int(np.ceil(rng.uniform(0.1, 0.5) * n))
        have[J.spread_order(n)[n - cut:]] = False
    if have.all():
        have[rng.integers(0, n)] = False
    if not have.any():
        have[rng.integers(0, n)] = True
    return have


def degrade(img: np.ndarray, q: int, r: float, k: int, have_fn):
    """Sender + loss + classical concealment.  Returns (small original, concealed RGB, aux planes, lost rows)."""
    H, W = img.shape[:2]
    w, h = P.lowres_size(W, H, r)
    small = img if (w, h) == (W, H) else cv2.resize(img, (w, h), interpolation=cv2.INTER_AREA)
    p = J.parse(J.encode(small, q, k))
    have = have_fn(p.n)
    dec, lost = J.decode_partial(p, have)
    base, aux = K.conceal_linear(dec, lost, return_aux=True)
    return small, base, aux, lost


def build_bank(files, per_image=10, per_draw=10, patch=64, seed=0):
    """uint8 arrays: aux planes (N, P, P, 12), target RGB (N, P, P, 3), q (N,)."""
    rng = np.random.default_rng(seed)
    A, Tg, Q = [], [], []
    for f in files:
        img = P.load_rgb(f)
        H, W = img.shape[:2]
        rmin = max(0.35, (patch + 8) / min(H, W))
        if rmin > 1.0:
            continue
        for _ in range(per_image):
            q = int(rng.integers(C.Q_RANGE[0], C.Q_RANGE[1] + 1))
            r = 1.0 if rng.random() < 0.3 else float(np.round(rng.uniform(rmin, 1.0), 2))
            k = int(rng.choice([1, 2, 4], p=[0.5, 0.3, 0.2]))
            small, _, aux, lost = degrade(img, q, r, k, lambda n: sample_loss(n, rng))
            h, w = small.shape[:2]
            ys = np.where(lost)[0]
            if len(ys) == 0:
                continue
            a8 = aux.copy()
            a8[..., 3] *= 255.0
            a8[..., 10] *= 255.0
            a8[..., 11] *= 255.0 / 4.0
            a8 = np.clip(np.rint(a8), 0, 255).astype(np.uint8)
            for _ in range(per_draw):
                y = int(ys[rng.integers(0, len(ys))])
                y0 = int(np.clip(y - rng.integers(0, patch), 0, h - patch))
                x0 = int(rng.integers(0, w - patch + 1))
                A.append(a8[y0:y0 + patch, x0:x0 + patch].copy())      # copies: views would keep every image alive
                Tg.append(small[y0:y0 + patch, x0:x0 + patch].copy())
                Q.append(q)
    return np.stack(A), np.stack(Tg), np.asarray(Q, np.float32)


def make_batch(bank, idx, cfg, rng):
    A, Tg, Q = bank
    a = A[idx].astype(np.float32)
    a[..., 3] /= 255.0
    a[..., 10] /= 255.0
    a[..., 11] *= 4.0 / 255.0
    x = np.stack([K.net_input(a[i], Q[idx[i]], cfg["mask_free"]) for i in range(len(idx))])
    tgt = Tg[idx].astype(np.float32) / 255.0
    mask = a[..., 3:4]
    flip = rng.random(len(idx)) < 0.5
    for arr in (x, tgt, mask):
        arr[flip] = arr[flip][:, :, ::-1]
    return x, tgt, mask


def make_loss(cfg, lam=0.3):
    def loss(params, x, tgt_rgb, mask):
        out = apply(params, x, cfg)
        rgb = (out - _OFF) @ _MINV.T
        if cfg["mask_free"]:                       # no mask to gate with: every pixel counts
            l1 = jnp.mean(jnp.abs(rgb - tgt_rgb))
            return (1 - lam) * l1 + lam * (1 - jnp.mean(nets.ssim_map(rgb, tgt_rgb)))
        l1 = jnp.sum(jnp.abs(rgb - tgt_rgb) * mask) / (3.0 * jnp.sum(mask) + 1e-6)
        s = nets.ssim_map(rgb, tgt_rgb)
        k = jnp.ones((7, 7, 1, 1), x.dtype)
        touch = jax.lax.conv_general_dilated(mask, k, (1, 1), "VALID", dimension_numbers=nets.DN) > 0
        wgt = touch.astype(x.dtype)
        ssim = jnp.sum(s * wgt) / (3.0 * jnp.sum(wgt) + 1e-6)
        return (1 - lam) * l1 + lam * (1 - ssim)
    return loss


def train(cfg, bank, steps=4000, batch=16, seed=0, lr_max=1e-3, log=None):
    rng = np.random.default_rng(seed + 777)
    params = jax.tree_util.tree_map(jnp.asarray, init(cfg, seed))
    opt = T.adam_init(params)
    lossf = make_loss(cfg)

    @jax.jit
    def step_fn(params, opt, x, tgt, mask, lr):
        l, g = jax.value_and_grad(lossf)(params, x, tgt, mask)
        g, _ = T.clip_global(g, 1.0)
        params, opt = T.adam_update(params, g, opt, lr)
        return params, opt, l
    N, t0, run = len(bank[0]), time.time(), []
    for k in range(steps):
        x, tgt, mask = make_batch(bank, rng.integers(0, N, batch), cfg, rng)
        params, opt, l = step_fn(params, opt, x, tgt, mask, T.lr_at(k, steps, lr_max))
        run.append(float(l))
        if log and (k + 1) % 500 == 0:
            log(f"  step {k + 1}: loss {np.mean(run[-500:]):.5f} ({time.time() - t0:.0f} s)")
    return params, time.time() - t0


def save(path, params, cfg, extra=None):
    flat = {}
    for k, (w, b) in enumerate(params):
        flat[f"w{k}"], flat[f"b{k}"] = np.asarray(w), np.asarray(b)
    flat["cfg"] = np.frombuffer(json.dumps({**cfg, **(extra or {})}).encode(), np.uint8)
    np.savez(path, **flat)


def load(path):
    z = np.load(path)
    meta = json.loads(bytes(z["cfg"]).decode())
    n = len([k for k in z.files if k.startswith("w")])
    return [(z[f"w{k}"], z[f"b{k}"]) for k in range(n)], {k: meta[k] for k in ("s", "D", "C", "mask_free")}


def count_params(params) -> int:
    return int(sum(np.prod(w.shape) + np.prod(b.shape) for w, b in params))
