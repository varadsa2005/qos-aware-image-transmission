"""Traditional DIP enhancer (plan Days 7-10), plus the guided filter used for chroma.

Pipeline (luma processed at the decoded resolution, where the 8x8 grid lives):
    decode -> Y deblock (bilateral | NLM | none) -> upscale (Lanczos/cubic)
           -> unsharp mask on Y -> luma-guided chroma refinement (guided filter)
"""
from __future__ import annotations

import cv2
import numpy as np

from . import pipeline as P


def bilateral_y(Y: np.ndarray, sigma_color: float, sigma_space: float = 1.5, d: int = 5) -> np.ndarray:
    """Tomasi & Manduchi (1998) Gaussian bilateral filter, eq. (5)-(6)."""
    return cv2.bilateralFilter(Y.astype(np.float32), d, float(sigma_color), float(sigma_space))


def nlm_y(Y: np.ndarray, h: float) -> np.ndarray:
    """Buades et al. (2005) NL-means with their 7x7 patch and 21x21 search window."""
    return cv2.fastNlMeansDenoising(P.to_uint8(Y), None, float(h), 7, 21).astype(np.float32)


def unsharp(Y: np.ndarray, sigma: float, amount: float) -> np.ndarray:
    """y + amount * (y - G_sigma * y)  (G&W Ch. 3, high-boost when amount > 1)."""
    if amount <= 0:
        return Y
    return Y + amount * (Y - cv2.GaussianBlur(Y, (0, 0), float(sigma)))


def guided_filter(I: np.ndarray, p: np.ndarray, radius: int, eps: float) -> np.ndarray:
    """He, Sun & Tang guided filter. I: (H,W) guide; p: (H,W) or (H,W,C) input.
    Local linear model q = a*I + b with a = cov(I,p)/(var(I)+eps)."""
    k = (2 * radius + 1, 2 * radius + 1)
    I = I.astype(np.float32)
    box = lambda z: cv2.blur(z, k, borderType=cv2.BORDER_REFLECT)  # noqa: E731
    mI = box(I)
    vI = box(I * I) - mI * mI
    out = np.empty_like(p, dtype=np.float32)
    chans = [p] if p.ndim == 2 else [p[..., c] for c in range(p.shape[2])]
    for c, pc in enumerate(chans):
        pc = pc.astype(np.float32)
        mp = box(pc)
        cov = box(I * pc) - mI * mp
        a = cov / (vI + eps)
        b = mp - a * mI
        q = box(a) * I + box(b)
        if p.ndim == 2:
            out[...] = q
        else:
            out[..., c] = q
    return out


DEFAULT = dict(deblock="none", strength=0.0, interp="lanczos", usm_sigma=1.0, usm_amount=0.0,
               chroma_eps=0.0, chroma_radius=3)


def deblock_and_upscale(dec_rgb: np.ndarray, out_size, deblock: str, strength: float, interp: str) -> np.ndarray:
    """Returns float32 YCbCr at the original size."""
    ycc = P.rgb2ycc(dec_rgb)
    if deblock == "bilateral" and strength > 0:
        ycc[..., 0] = bilateral_y(ycc[..., 0], strength)
    elif deblock == "nlm" and strength > 0:
        ycc[..., 0] = nlm_y(ycc[..., 0], strength)
    return P.upscale(ycc, out_size, interp)


def finish(up_ycc: np.ndarray, usm_sigma: float, usm_amount: float, chroma_eps: float, chroma_radius: int) -> np.ndarray:
    """Sharpen luma, refine chroma with the (sharpened) luma as guide, convert to uint8 RGB."""
    out = up_ycc.copy()
    out[..., 0] = unsharp(up_ycc[..., 0], usm_sigma, usm_amount)
    if chroma_eps > 0:
        out[..., 1:] = guided_filter(out[..., 0], up_ycc[..., 1:], int(chroma_radius), float(chroma_eps))
    return P.to_uint8(P.ycc2rgb(out))


def enhance_classical(dec_rgb: np.ndarray, q: int, r: float, out_size, params: dict) -> np.ndarray:
    p = {**DEFAULT, **params}
    up = deblock_and_upscale(dec_rgb, out_size, p["deblock"], p["strength"], p["interp"])
    return finish(up, p["usm_sigma"], p["usm_amount"], p["chroma_eps"], p["chroma_radius"])
