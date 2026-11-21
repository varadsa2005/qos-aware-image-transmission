"""Receiver-side enhancement API (plan Day 9).

    from smartqos_dl.enhance import enhance, estimate_quality
    q = estimate_quality(jpeg_bytes)                   # from the DQT table
    out = enhance(decoded_bgr, q, r, out_size=(W, H))  # same channel order back

enhance() sees only the decoded image, q, r and the original size (metadata the
receiver must know to restore the image anyway); it never sees the original.

Methods
    none       decode -> INTER_CUBIC (the project's current pipeline)
    classical  tuned bilateral/NLM + Lanczos + unsharp luma + guided chroma
    dl:<name>  a trained QRNet checkpoint used as-is (e.g. dl:D_pure_rgb)
    hybrid     QRNet luma (H_core) + per-(q,r)-bucket tuned blend, unsharp and
               luma-guided chroma (the selected method)
    dncnn3     pretrained DnCNN-3 (Zhang et al. 2017) on luma, chroma untouched
"""
from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from . import classical as K, config as C, nets, pipeline as P, train as T, torchfree
from .pipeline import estimate_quality  # noqa: F401  (re-export for the teammate)

PRETRAINED = C.PRETRAINED


def hybrid_post(ycc_dl: np.ndarray, y_base: np.ndarray, p: dict) -> np.ndarray:
    """Blend the network's luma correction by alpha, unsharp it, then refine chroma
    with a guided filter whose guide is the restored luma."""
    Y = y_base + p["alpha"] * (ycc_dl[..., 0] - y_base)
    Y = K.unsharp(Y, p["usm_sigma"], p["usm_amount"])
    out = ycc_dl.copy()
    out[..., 0] = Y
    if p["chroma_eps"] > 0:
        out[..., 1:] = K.guided_filter(Y, ycc_dl[..., 1:], int(p["chroma_radius"]), float(p["chroma_eps"]))
    return P.to_uint8(P.ycc2rgb(out))


_dn_jit = jax.jit(nets.dncnn_apply)


class Enhancer:
    def __init__(self, method: str = "hybrid", root: Path = C.OUT):
        self.method, self.root = method, Path(root)
        if method == "classical":
            self.table = json.load(open(self.root / "tuning" / "classical_params.json"))
        elif method == "hybrid":
            self.params, self.cfg, _ = T.load(self.root / "checkpoints" / "H_core.npz")
            self.table = json.load(open(self.root / "tuning" / "hybrid_params.json"))
        elif method.startswith("dl:"):
            self.params, self.cfg, _ = T.load(self.root / "checkpoints" / f"{method[3:]}.npz")
        elif method == "dncnn3":
            self.dparams = nets.dncnn_params_from_state_dict(torchfree.load(PRETRAINED / "dncnn3.pth"))
        elif method != "none":
            raise ValueError(method)

    def bucket(self, q, r):
        return self.table[f"{C.q_bucket(int(q))}_{C.r_bucket(float(r))}"]

    def __call__(self, dec_rgb: np.ndarray, q: int, r: float, out_size) -> np.ndarray:
        m = self.method
        if m == "none":
            return P.restore_baseline(dec_rgb, out_size)
        if m == "classical":
            return K.enhance_classical(dec_rgb, q, r, out_size, self.bucket(q, r))
        if m.startswith("dl:"):
            return P.to_uint8(P.ycc2rgb(T.restore_ycc(self.params, self.cfg, dec_rgb, q, r, out_size)))
        if m == "hybrid":
            ycc_dl, base = T.restore_ycc(self.params, self.cfg, dec_rgb, q, r, out_size, return_base=True)
            return hybrid_post(ycc_dl, base[..., 0], self.bucket(q, r))
        if m == "dncnn3":
            up = P.upscale(dec_rgb.astype(np.float32), out_size, "cubic")
            ycc = P.rgb2ycc(up)
            ys = (16.0 + 219.0 * ycc[..., 0] / 255.0) / 255.0  # MATLAB rgb2ycbcr luma it was trained on
            o = np.asarray(_dn_jit(self.dparams, jnp.asarray(ys[None, ..., None], jnp.float32)))[0, ..., 0]
            ycc[..., 0] += (o - ys) * 255.0 * 255.0 / 219.0
            return P.to_uint8(P.ycc2rgb(ycc))
        raise ValueError(m)


@lru_cache(maxsize=8)
def _enhancer(method: str, root: str) -> Enhancer:
    return Enhancer(method, Path(root))


def enhance(img: np.ndarray, q: int, r: float, params: dict | None = None, out_size=None,
            bgr: bool = True, method: str = "hybrid", root=C.OUT) -> np.ndarray:
    """Plan Day 9 signature.  img: decoded uint8 image (low-res), BGR if bgr=True.
    out_size=(W, H) of the original; if None it is inferred as round(w/r), round(h/r)."""
    if out_size is None:
        h, w = img.shape[:2]
        out_size = (int(round(w / r)), int(round(h / r)))
    rgb = img[..., ::-1] if bgr else img
    out = _enhancer(method, str(root))(np.ascontiguousarray(rgb), int(q), float(r), out_size)
    return np.ascontiguousarray(out[..., ::-1]) if bgr else out
