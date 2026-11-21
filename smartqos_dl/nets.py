"""Networks (JAX, functional style: params are lists of (W, b) NumPy/JAX arrays).

QRNet  - lightweight residual CNN operating on the full-size (cubic-upscaled)
         image.  Options:
           mode : 'y'   luma only (1 -> 1 channel)
                  'ycc' joint YCbCr (3 -> 3)
                  'rgb' plain RGB (3 -> 3), the 'pure DL' baseline
           cond : append constant q/100 and r planes (side information the
                  receiver has: q from the DQT table, r from the image size)
           grid : append sin/cos of the JPEG block phase at the decoded
                  resolution (period 8 for luma, plus 16 for chroma MCUs)
           s    : pixel-unshuffle factor (FFDNet-style reversible downsampling)
         The last layer is zero-initialised, so an untrained QRNet is exactly the
         cubic baseline and training can only move away from it if that helps.
DnCNN3 - Zhang et al. (2017) blind model, 20 conv layers, 64 channels,
         residual (output = x - n), weights from the KAIR model zoo.
"""
from __future__ import annotations

import math

import jax
import jax.numpy as jnp
import numpy as np

DN = ("NHWC", "HWIO", "NHWC")


def conv(x, w, b):
    return jax.lax.conv_general_dilated(x, w, (1, 1), "SAME", dimension_numbers=DN) + b


def pixel_unshuffle(x, s):
    if s == 1:
        return x
    n, h, w, c = x.shape
    x = x.reshape(n, h // s, s, w // s, s, c).transpose(0, 1, 3, 2, 4, 5)
    return x.reshape(n, h // s, w // s, s * s * c)


def pixel_shuffle(x, s):
    if s == 1:
        return x
    n, h, w, c = x.shape
    co = c // (s * s)
    x = x.reshape(n, h, w, s, s, co).transpose(0, 1, 3, 2, 4, 5)
    return x.reshape(n, h * s, w * s, co)


# ------------------------------------------------------------ QRNet config
def img_channels(cfg) -> int:
    return 1 if cfg["mode"] == "y" else 3


def periods(cfg):
    return (8,) if cfg["mode"] == "y" else (8, 16)


def in_channels(cfg) -> int:
    c = img_channels(cfg)
    if cfg.get("cond"):
        c += 2
    if cfg.get("grid"):
        c += 4 * len(periods(cfg))
    return c


def init_qrnet(cfg, seed: int = 0):
    rng = np.random.default_rng(seed)
    s, D, C = cfg["s"], cfg["D"], cfg["C"]
    cin = in_channels(cfg) * s * s
    cout = img_channels(cfg) * s * s
    chans = [cin] + [C] * (D - 1) + [cout]
    params = []
    ci = img_channels(cfg)
    for k, (a, b) in enumerate(zip(chans[:-1], chans[1:])):
        if k == D - 1:  # zero-init residual head: the untrained net is the cubic baseline
            w = np.zeros((3, 3, a, b), np.float32)
        else:           # He / Kaiming normal for ReLU, fan-in of the image channels
            fan = ci * s * s if k == 0 else a
            w = rng.normal(0.0, math.sqrt(2.0 / (9 * fan)), (3, 3, a, b)).astype(np.float32)
            if k == 0 and a > ci * s * s:
                # Side-information channels (q, r, grid phase) start with zero weight so they
                # cannot swamp the image signal at initialisation; they grow only if useful.
                # After pixel-unshuffle, input channel index = (dy*s + dx)*c_in + ch.
                ch = np.arange(a) % in_channels(cfg)
                w[:, :, ch >= ci, :] = 0.0
        params.append((w, np.zeros((b,), np.float32)))
    return params


def qrnet_apply(params, x, base, cfg):
    """x: (N,H,W,in_channels) network input; base: (N,H,W,img_channels) image to correct."""
    s = cfg["s"]
    z = pixel_unshuffle(x, s)
    last = len(params) - 1
    for k, (w, b) in enumerate(params):
        z = conv(z, w, b)
        if k < last:
            z = jax.nn.relu(z)
    return base + pixel_shuffle(z, s)


def count_params(params) -> int:
    return int(sum(np.prod(w.shape) + np.prod(b.shape) for w, b in params))


def macs_per_pixel(cfg) -> float:
    """Multiply-accumulates per full-resolution pixel."""
    s, D, C = cfg["s"], cfg["D"], cfg["C"]
    cin, cout = in_channels(cfg) * s * s, img_channels(cfg) * s * s
    per_pos = 9 * (cin * C + (D - 2) * C * C + C * cout)
    return per_pos / (s * s)


# ------------------------------------------------------- conditioning maps
def cond_maps(H, W, q, r, sx, sy, x0=0, y0=0, cfg=None, xp=np):
    """(H,W,k) float32 maps; xp = numpy (training batches) or jax.numpy (in-graph at
    inference) so both paths use one formula.  sx = w/W, sy = h/H are the
    decoded/original ratios; a full-resolution pixel x maps to decoded coordinate
    (x + 0.5) * sx - 0.5 (half-pixel convention of cv2.INTER_CUBIC)."""
    maps = []
    ones = xp.ones((H, W), xp.float32)
    if cfg.get("cond"):
        maps += [ones * (q / 100.0), ones * r]
    if cfg.get("grid"):
        xd = (xp.arange(W, dtype=xp.float32) + x0 + 0.5) * sx - 0.5
        yd = (xp.arange(H, dtype=xp.float32) + y0 + 0.5) * sy - 0.5
        for per in periods(cfg):
            tx, ty = 2 * xp.pi * xd / per, 2 * xp.pi * yd / per
            maps += [ones * xp.sin(tx)[None, :], ones * xp.cos(tx)[None, :],
                     ones * xp.sin(ty)[:, None], ones * xp.cos(ty)[:, None]]
    if not maps:
        return xp.zeros((H, W, 0), xp.float32)
    return xp.stack(maps, -1).astype(xp.float32)


# ------------------------------------------------------------- DnCNN-3
def dncnn_params_from_state_dict(sd):
    """KAIR keys model.{0,2,...,38}.weight (O,I,kh,kw) -> list of (HWIO, b)."""
    idx = sorted({int(k.split(".")[1]) for k in sd if k.endswith(".weight")})
    out = []
    for i in idx:
        w = sd[f"model.{i}.weight"].transpose(2, 3, 1, 0).astype(np.float32)
        out.append((w, sd[f"model.{i}.bias"].astype(np.float32)))
    return out


def dncnn_apply(params, x):
    z = x
    last = len(params) - 1
    for k, (w, b) in enumerate(params):
        z = conv(z, w, b)
        if k < last:
            z = jax.nn.relu(z)
    return x - z


# ------------------------------------------------------------------ SSIM
def ssim_map(x, y, C1=0.01 ** 2, C2=0.03 ** 2, win=7):
    """Valid-region SSIM map, 7x7 uniform window, sample covariance (= skimage);
    x, y: (N,H,W,C) in [0,1].  Channels are processed independently."""
    n, h, w, c = x.shape
    k = jnp.ones((win, win, 1, c), x.dtype) / (win * win)

    def f(z):
        return jax.lax.conv_general_dilated(z, k, (1, 1), "VALID", dimension_numbers=DN, feature_group_count=c)

    ux, uy = f(x), f(y)
    uxx, uyy, uxy = f(x * x), f(y * y), f(x * y)
    cn = win * win / (win * win - 1.0)
    vx, vy, vxy = cn * (uxx - ux * ux), cn * (uyy - uy * uy), cn * (uxy - ux * uy)
    return ((2 * ux * uy + C1) * (2 * vxy + C2)) / ((ux * ux + uy * uy + C1) * (vx + vy + C2))


# JPEG/JFIF YCbCr <-> RGB on [0,1]-scaled tensors (offset 128/255)
_M = jnp.array([[0.299, 0.587, 0.114], [-0.168736, -0.331264, 0.5], [0.5, -0.418688, -0.081312]], jnp.float32)
_Minv = jnp.linalg.inv(_M)
_OFF = jnp.array([0.0, 128.0 / 255.0, 128.0 / 255.0], jnp.float32)


def ycc01_to_rgb01(z):
    return (z - _OFF) @ _Minv.T
