"""JPEG 2000 as a second codec.

JPEG 2000 codes the image with a wavelet transform instead of 8 x 8 DCT blocks, so at a low bit rate it blurs rather
than showing blocks.  Encoding uses Pillow's OpenJPEG binding with the irreversible 9/7 wavelet and the colour
transform switched on (mct=1); without the colour transform (OpenCV's default) JPEG 2000 does worse than JPEG.

Settings: a compression ratio k (raw 24-bit RGB size / file size) and the same resize ratio r as the JPEG path.
The receiver decodes and upscales with a cubic filter; QRNet is not used, because it is trained on JPEG block
artefacts.  A file counts only when it arrives complete (no partial decode in this version).

    sizes = image_sizes(img)              # (K, R) file bytes, what the sender can measure before sending
    pick  = choose_for_image(img, ctx, "deadline", deadline_ms=D, max_bpp=b, sizes=sizes)
    both  = choose_codec(img, ctx, ...)   # the better of the JPEG and the JPEG 2000 choice for this image
"""
from __future__ import annotations

import io
import time
from dataclasses import dataclass

import cv2
import numpy as np
from PIL import Image

from . import config as C, level1 as L1, pipeline as P, systems as S

KG = np.array([8, 12, 16, 24, 32, 48, 64, 96, 128, 192, 256], float)     # compression ratios
RG = np.array([1.0, 0.75, 0.5, 0.35, 0.25])                               # resize ratios
CACHE = C.OUT / "j2k" / "cache_sandbox.npz"


def encode(img: np.ndarray, k: float, r: float = 1.0) -> bytes:
    H, W = img.shape[:2]
    w, h = P.lowres_size(W, H, float(r))
    small = img if (w, h) == (W, H) else cv2.resize(img, (w, h), interpolation=cv2.INTER_AREA)
    buf = io.BytesIO()
    Image.fromarray(small).save(buf, "JPEG2000", quality_mode="rates", quality_layers=[float(k)], irreversible=True, mct=1)
    return buf.getvalue()


def decode(data: bytes, out_size: tuple[int, int]) -> np.ndarray:
    small = np.asarray(Image.open(io.BytesIO(data)).convert("RGB"))
    return P.upscale(small, out_size, "cubic")


def image_sizes(img: np.ndarray) -> np.ndarray:
    out = np.empty((len(KG), len(RG)))
    for b, r in enumerate(RG):
        for a, k in enumerate(KG):
            out[a, b] = len(encode(img, k, r))
    return out


def score(img: np.ndarray, k: float, r: float) -> tuple[float, float, int, float]:
    """(SSIM, PSNR, bytes, decode + upscale ms) of one setting, against the original at full size."""
    H, W = img.shape[:2]
    data = encode(img, k, r)
    t = time.perf_counter()
    out = decode(data, (W, H))
    ms = (time.perf_counter() - t) * 1000.0
    return P.ssim_rgb(img, out), P.psnr(img, out), len(data), ms


@dataclass
class J2KCache:
    ids: np.ndarray
    pixels: np.ndarray        # (I,)
    nbytes: np.ndarray        # (I, K, R)
    ssim: np.ndarray
    psnr: np.ndarray
    cpu_ms: np.ndarray

    @classmethod
    def load(cls, path=CACHE):
        if not path.exists():
            raise FileNotFoundError(f"{path} not found: run  python scripts/experiment_j2k.py --cache-only")
        z = np.load(path)
        assert np.allclose(z["k"], KG) and np.allclose(z["r"], RG), "cache grid differs from j2k.KG / RG"
        return cls(z["ids"], z["pixels"], z["bytes"], z["ssim"], z["psnr"], z["cpu_ms"])


_CACHE = None


def cache() -> J2KCache:
    global _CACHE
    if _CACHE is None:
        _CACHE = J2KCache.load()
    return _CACHE


def choose_for_image(img, context, mode="deadline", deadline_ms=None, max_bpp=None, sizes=None, guard=True) -> dict:
    """Same rule as systems.choose_for_image, over JPEG 2000 settings (k, r) x transport (P, W, T)."""
    net = S.nearest(context, list(L1.load_policy()))
    table, ca = S._table(net), cache()
    if guard:
        deadline_ms = S.guarded_deadline(context, net, deadline_ms)
    H, W = img.shape[:2]
    px = float(H * W)
    sizes = image_sizes(img) if sizes is None else sizes
    st = table.stats(sizes)                                                 # (K, R, P, W, T)
    ssim = ca.ssim.mean(0)[..., None, None, None]
    cpu = ((ca.cpu_ms / (ca.pixels[:, None, None] / 1e6)).mean(0) * px / 1e6)[..., None, None, None]
    exp = st["p_ok"] * ssim
    t95 = st["t95"] + cpu
    bpp = st["wire"] * 8.0 / px
    ok = np.ones(exp.shape, bool)
    if deadline_ms is not None:
        ok &= t95 <= deadline_ms
    if max_bpp is not None:
        ok &= bpp <= max_bpp
    met = bool(ok.any())
    if not met:
        ok = np.ones(exp.shape, bool)
        sc = -t95 if deadline_ms is not None else exp
    else:
        sc = exp - 1e-6 * bpp
    a, b, pi, wi, ti = np.unravel_index(int(np.argmax(np.where(ok, sc, -np.inf))), exp.shape)
    return dict(codec="j2k", k=float(KG[a]), r=float(RG[b]), payload=int(table.payloads[pi]), window=int(table.windows[wi]),
                retries=int(table.retries[ti]), exp_ssim=float(exp[a, b, pi, wi, ti]), t95_ms=float(t95[a, b, pi, wi, ti]),
                wire_bpp=float(bpp[a, b, pi, wi, ti]), file_bytes=int(sizes[a, b]), network=net, met=met)


def choose_codec(img, context, mode="deadline", deadline_ms=None, max_bpp=None, jpeg_sizes=None, j2k_sizes=None) -> dict:
    """The better of the JPEG choice and the JPEG 2000 choice for this image: a choice that meets the constraints
    beats one that does not; among those that meet them, the higher expected SSIM (fewer bits on a tie)."""
    pj = S.choose_for_image(img, context, mode, deadline_ms=deadline_ms, max_bpp=max_bpp, sizes=jpeg_sizes)
    pk = choose_for_image(img, context, mode, deadline_ms=deadline_ms, max_bpp=max_bpp, sizes=j2k_sizes)
    pj = dict(pj, codec="jpeg")
    if pj["met"] != pk["met"]:
        return pj if pj["met"] else pk
    if not pj["met"]:
        return pj if pj["t95_ms"] <= pk["t95_ms"] else pk
    return pj if (pj["exp_ssim"] - 1e-6 * pj["wire_bpp"]) >= (pk["exp_ssim"] - 1e-6 * pk["wire_bpp"]) else pk


CODECS = ("j2k", "jpeg", "auto")
DEFAULT_CODEC = "j2k"          # the upgrade: JPEG 2000 by default (docs/JPEG2000_UPGRADE.md); JPEG for compatibility


def choose(img, context, mode="deadline", deadline_ms=None, max_bpp=None, codec=DEFAULT_CODEC, **kw) -> dict:
    """One entry point for the sender.
    codec="j2k"  (default) JPEG 2000: higher SSIM than JPEG at the same bits on all 10 test networks
    codec="jpeg" the original JPEG + QRNet path, for receivers that cannot open JPEG 2000 or need restart slices
    codec="auto" per image, whichever promises the higher expected SSIM (measured weaker than always-j2k)"""
    if codec not in CODECS:
        raise ValueError(f"codec must be one of {CODECS}, got {codec!r}")
    if codec == "jpeg":
        return dict(S.choose_for_image(img, context, mode, deadline_ms=deadline_ms, max_bpp=max_bpp,
                                       sizes=kw.get("jpeg_sizes")), codec="jpeg")
    if codec == "j2k":
        return choose_for_image(img, context, mode, deadline_ms=deadline_ms, max_bpp=max_bpp, sizes=kw.get("j2k_sizes"))
    return choose_codec(img, context, mode, deadline_ms=deadline_ms, max_bpp=max_bpp,
                        jpeg_sizes=kw.get("jpeg_sizes"), j2k_sizes=kw.get("j2k_sizes"))
