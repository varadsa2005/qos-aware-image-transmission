"""Receiver-side repair of lost JPEG slices (research plan, Section 6C; contribution C1).

    conceal_linear()   classical spatial concealment: each lost band is interpolated between the valid rows
                       above and below it (replicated when only one side exists)
    repair()           'grey' | 'linear' | 'slicenet' | 'slicenet_nomask' at the decoded resolution
    SliceNet           a small CNN that corrects the interpolated band.  It sees the loss mask, the two boundary
                       rows and the position inside the band; its output is gated by the mask, so pixels of
                       slices that arrived are never changed, and without loss the image is returned as is.
"""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import numpy as np

from . import config as C, pipeline as P

AUX = 12            # concealed YCbCr (3), mask (1), top row (3), bottom row (3), position (1), band height (1)
HEIGHT_NORM = 64.0


def lost_runs(lost: np.ndarray) -> list[tuple[int, int]]:
    """[a, b) runs of consecutive lost rows."""
    d = np.diff(np.concatenate([[0], lost.astype(np.int8), [0]]))
    return list(zip(np.where(d == 1)[0].tolist(), np.where(d == -1)[0].tolist()))


def conceal_linear(rgb: np.ndarray, lost: np.ndarray, return_aux: bool = False):
    """Linear interpolation across each lost band, in YCbCr.  The valid row touching a band keeps its luma but
    takes its chroma from the next row away, because the decoder's chroma upsampling mixed grey into it.
    return_aux=True also returns the (H, W, 12) float32 input planes of SliceNet (0-255 scale for YCbCr)."""
    H, W = rgb.shape[:2]
    ycc = P.rgb2ycc(rgb)
    lost = np.asarray(lost, bool)
    runs = lost_runs(lost)
    top_map, bot_map = ycc.copy(), ycc.copy()
    pos = np.zeros((H, W), np.float32)
    height = np.zeros((H, W), np.float32)
    for a, b in runs:                                   # chroma of the two touching rows
        if a - 2 >= 0 and not lost[a - 2]:
            ycc[a - 1, :, 1:] = ycc[a - 2, :, 1:]
        if b + 1 < H and not lost[b + 1]:
            ycc[b, :, 1:] = ycc[b + 1, :, 1:]
    for a, b in runs:
        top = ycc[a - 1] if a > 0 else None
        bot = ycc[b] if b < H else None
        if top is None and bot is None:
            ycc[a:b] = 128.0
            top = bot = np.full((W, 3), 128.0, np.float32)
        elif top is None:
            top = bot
        elif bot is None:
            bot = top
        w = (np.arange(a, b, dtype=np.float32) - (a - 1)) / (b - a + 1)
        ycc[a:b] = (1 - w)[:, None, None] * top[None] + w[:, None, None] * bot[None]
        top_map[a:b], bot_map[a:b] = top[None], bot[None]
        pos[a:b] = w[:, None]
        height[a:b] = min(b - a, 4 * HEIGHT_NORM) / HEIGHT_NORM
    out = P.to_uint8(P.ycc2rgb(ycc)) if runs else rgb
    if not return_aux:
        return out
    mask = np.repeat(lost[:, None], W, 1).astype(np.float32)
    aux = np.concatenate([ycc, mask[..., None], top_map, bot_map, pos[..., None], height[..., None]], -1)
    return out, aux.astype(np.float32)


# ------------------------------------------------------------------------------- SliceNet inference
def net_input(aux: np.ndarray, q: float, mask_free: bool = False) -> np.ndarray:
    """(H, W, 12) planes from conceal_linear -> network input in [0, 1]."""
    x = aux.copy()
    x[..., :3] /= 255.0
    x[..., 4:10] /= 255.0
    qp = np.full(x.shape[:2] + (1,), q / 100.0, np.float32)
    if mask_free:
        return np.concatenate([x[..., :3], qp], -1)
    return np.concatenate([x, qp], -1)


@lru_cache(maxsize=4)
def _load(name: str, root: str):
    from . import slicenet as S
    return S.load(Path(root) / "checkpoints" / f"{name}.npz")


def repair(rgb: np.ndarray, lost: np.ndarray, q: int, method: str = "slicenet", root=C.OUT) -> np.ndarray:
    """Decoded image with grey-filled lost slices -> repaired image, same size.  Nothing lost: returned as is."""
    lost = np.asarray(lost, bool)
    if method == "grey" or not lost.any():
        return rgb
    if method == "linear":
        return conceal_linear(rgb, lost)
    if method not in ("slicenet", "slicenet_nomask"):
        raise ValueError(method)
    from . import slicenet as S
    base, aux = conceal_linear(rgb, lost, return_aux=True)
    params, cfg = _load("slicenet" if method == "slicenet" else "slicenet_nomask", str(root))
    net = P.to_uint8(P.ycc2rgb(S.apply_image(params, cfg, aux, float(q))))
    if method == "slicenet_nomask":
        return net
    out = base.copy()                      # rows of slices that arrived are returned exactly as concealed
    out[lost] = net[lost]
    return out
