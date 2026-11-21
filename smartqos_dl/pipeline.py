"""Image side of the Smart QoS pipeline (deck slide 6), metrics and helpers.

transmit()          : resize (INTER_AREA) -> Pillow JPEG, 4:2:0 -> decode
restore_baseline()  : decode -> INTER_CUBIC back to the original size
ssim_rgb()          : identical to skimage structural_similarity(channel_axis=2,
                      data_range=255) with its 7x7 defaults (C1=6.5025, C2=58.5225)
estimate_quality()  : q from the luminance quantisation table (plan Day 9)
"""
from __future__ import annotations

import io
from functools import lru_cache

import cv2
import numpy as np
from PIL import Image


# --------------------------------------------------------------------- I/O
def load_rgb(path) -> np.ndarray:
    return np.asarray(Image.open(path).convert("RGB"))


def load_gray(path) -> np.ndarray:
    return np.asarray(Image.open(path).convert("L"))


# ----------------------------------------------------------- transmitter
def lowres_size(W: int, H: int, r: float) -> tuple[int, int]:
    if r >= 1.0:
        return W, H
    return max(8, int(round(W * r))), max(8, int(round(H * r)))


def transmit(img_rgb: np.ndarray, q: int, r: float):
    """Sender side. Returns (jpeg_bytes, decoded_rgb_lowres)."""
    H, W = img_rgb.shape[:2]
    w, h = lowres_size(W, H, r)
    small = img_rgb if (w, h) == (W, H) else cv2.resize(img_rgb, (w, h), interpolation=cv2.INTER_AREA)
    buf = io.BytesIO()
    Image.fromarray(small).save(buf, format="JPEG", quality=int(q), subsampling=2)
    data = buf.getvalue()
    dec = np.asarray(Image.open(io.BytesIO(data)).convert("RGB"))
    return data, dec


def transmit_gray(img_y: np.ndarray, q: int, r: float):
    """Same as transmit() for a single luminance plane (used for gray training images)."""
    H, W = img_y.shape[:2]
    w, h = lowres_size(W, H, r)
    small = img_y if (w, h) == (W, H) else cv2.resize(img_y, (w, h), interpolation=cv2.INTER_AREA)
    buf = io.BytesIO()
    Image.fromarray(small).save(buf, format="JPEG", quality=int(q))
    data = buf.getvalue()
    dec = np.asarray(Image.open(io.BytesIO(data)).convert("L"))
    return data, dec


def upscale(img: np.ndarray, out_size: tuple[int, int], method: str = "cubic") -> np.ndarray:
    """out_size = (W, H). Works on uint8 or float32 arrays."""
    if (img.shape[1], img.shape[0]) == tuple(out_size):
        return img.copy()
    interp = {"cubic": cv2.INTER_CUBIC, "lanczos": cv2.INTER_LANCZOS4, "linear": cv2.INTER_LINEAR}[method]
    return cv2.resize(img, tuple(out_size), interpolation=interp)


def restore_baseline(dec_rgb: np.ndarray, out_size: tuple[int, int]) -> np.ndarray:
    """The pipeline with no enhancement (deck slide 6, step 5)."""
    return upscale(dec_rgb, out_size, "cubic")


# ------------------------------------------------- colour (JFIF full range)
_M = np.array([[0.299, 0.587, 0.114],
               [-0.168736, -0.331264, 0.5],
               [0.5, -0.418688, -0.081312]], np.float32)
_Minv = np.linalg.inv(_M).astype(np.float32)
_OFF = np.array([0.0, 128.0, 128.0], np.float32)


def rgb2ycc(img: np.ndarray) -> np.ndarray:
    """uint8/float RGB (0-255) -> float32 YCbCr (0-255), JPEG's own transform."""
    return img.astype(np.float32) @ _M.T + _OFF


def ycc2rgb(ycc: np.ndarray) -> np.ndarray:
    """float32 YCbCr -> float32 RGB (unclipped)."""
    return (ycc - _OFF) @ _Minv.T


def to_uint8(x: np.ndarray) -> np.ndarray:
    return np.clip(np.rint(x), 0, 255).astype(np.uint8)


# ---------------------------------------------------------------- metrics
def _ssim_plane(x: np.ndarray, y: np.ndarray, C1: float, C2: float, win: int = 7) -> float:
    k = (win, win)
    ux = cv2.blur(x, k, borderType=cv2.BORDER_REFLECT)
    uy = cv2.blur(y, k, borderType=cv2.BORDER_REFLECT)
    uxx = cv2.blur(x * x, k, borderType=cv2.BORDER_REFLECT)
    uyy = cv2.blur(y * y, k, borderType=cv2.BORDER_REFLECT)
    uxy = cv2.blur(x * y, k, borderType=cv2.BORDER_REFLECT)
    n = win * win
    cov = n / (n - 1.0)  # skimage use_sample_covariance=True
    vx = cov * (uxx - ux * ux)
    vy = cov * (uyy - uy * uy)
    vxy = cov * (uxy - ux * uy)
    S = ((2 * ux * uy + C1) * (2 * vxy + C2)) / ((ux * ux + uy * uy + C1) * (vx + vy + C2))
    p = (win - 1) // 2
    return float(S[p:-p, p:-p].mean())


def ssim_rgb(a: np.ndarray, b: np.ndarray, data_range: float = 255.0) -> float:
    """Mean SSIM over channels; equals skimage's structural_similarity(a, b,
    channel_axis=2, data_range=255) to ~1e-12 (verified in tests)."""
    C1, C2 = (0.01 * data_range) ** 2, (0.03 * data_range) ** 2
    a = a.astype(np.float64)
    b = b.astype(np.float64)
    if a.ndim == 2:
        return _ssim_plane(a, b, C1, C2)
    return float(np.mean([_ssim_plane(a[..., c], b[..., c], C1, C2) for c in range(a.shape[2])]))


def psnr(a: np.ndarray, b: np.ndarray) -> float:
    mse = np.mean((a.astype(np.float64) - b.astype(np.float64)) ** 2)
    return float("inf") if mse == 0 else float(10 * np.log10(255.0 ** 2 / mse))


def bpp(n_bytes: int, W: int, H: int) -> float:
    """Deck slide 10: bits per ORIGINAL pixel."""
    return n_bytes * 8.0 / (W * H)


# --------------------------------------------------- quality estimation
_STD_LUMA = np.array([
    16, 11, 10, 16, 24, 40, 51, 61, 12, 12, 14, 19, 26, 58, 60, 55,
    14, 13, 16, 24, 40, 57, 69, 56, 14, 17, 22, 29, 51, 87, 80, 62,
    18, 22, 37, 56, 68, 109, 103, 77, 24, 35, 55, 64, 81, 104, 113, 92,
    49, 64, 78, 87, 103, 121, 120, 101, 72, 92, 95, 98, 112, 100, 103, 99], np.int64)


@lru_cache(maxsize=None)
def _libjpeg_table(q: int) -> tuple:
    scale = 5000 // q if q < 50 else 200 - 2 * q
    t = (_STD_LUMA * scale + 50) // 100
    return tuple(np.clip(t, 1, 255).tolist())


def estimate_quality(jpeg_bytes: bytes) -> int:
    """Invert libjpeg's quality scaling from the luminance DQT table.
    Pillow exposes the tables in natural (row-major) order as of Pillow >= 9;
    we compare against both orders and keep the better match."""
    im = Image.open(io.BytesIO(jpeg_bytes))
    t = np.array(im.quantization[0], np.int64)
    zz = _zigzag_to_natural(t)
    best, bq = None, 50
    for q in range(1, 101):
        ref = np.array(_libjpeg_table(q))
        e = min(np.abs(ref - t).sum(), np.abs(ref - zz).sum())
        if best is None or e < best:
            best, bq = e, q
    return bq


_ZZ = np.array([0, 1, 8, 16, 9, 2, 3, 10, 17, 24, 32, 25, 18, 11, 4, 5, 12, 19, 26, 33, 40, 48,
                41, 34, 27, 20, 13, 6, 7, 14, 21, 28, 35, 42, 49, 56, 57, 50, 43, 36, 29, 22,
                15, 23, 30, 37, 44, 51, 58, 59, 52, 45, 38, 31, 39, 46, 53, 60, 61, 54, 47, 55,
                62, 63])


def _zigzag_to_natural(t: np.ndarray) -> np.ndarray:
    out = np.empty(64, np.int64)
    out[_ZZ] = t
    return out


def decoded_scale(dec_shape, out_size) -> tuple[float, float]:
    """Receiver-side estimate of r from decoded vs original size."""
    h, w = dec_shape[:2]
    W, H = out_size
    return w / W, h / H


def ssim_rgb_fast(a: np.ndarray, b: np.ndarray) -> float:
    """float32 version for tuning loops (within ~1e-7 of ssim_rgb); report with ssim_rgb."""
    C1, C2 = (0.01 * 255) ** 2, (0.03 * 255) ** 2
    a = a.astype(np.float32)
    b = b.astype(np.float32)
    vals = []
    for c in range(a.shape[2]):
        vals.append(_ssim_plane(a[..., c], b[..., c], C1, C2))
    return float(np.mean(vals))


def evaluate(img_rgb: np.ndarray, q: int, r: float, enhancer=None) -> dict:
    """Plan Day 6: resize (INTER_AREA) -> JPEG (Pillow, 4:2:0) -> decode -> restore to the original
    size (INTER_CUBIC, or `enhancer(dec, q, r, (W, H))`) -> score against the ORIGINAL."""
    H, W = img_rgb.shape[:2]
    data, dec = transmit(img_rgb, q, r)
    out = restore_baseline(dec, (W, H)) if enhancer is None else enhancer(dec, q, r, (W, H))
    return dict(psnr=psnr(img_rgb, out), ssim=ssim_rgb(img_rgb, out), bpp=bpp(len(data), W, H), n_bytes=len(data))
