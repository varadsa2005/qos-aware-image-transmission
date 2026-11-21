"""Quality measures beyond SSIM and PSNR (limitation L3 of the report).

    ms_ssim(a, b)    multi-scale SSIM on luma (Wang, Simoncelli and Bovik 2003): 5 scales, standard weights,
                     11 x 11 Gaussian window with sigma 1.5.  Higher is better; 1 = identical.
    gmsd(a, b)       gradient magnitude similarity deviation (Xue et al. 2014) on luma: Prewitt gradients after
                     2 x 2 averaging, c = 170.  Lower is better; 0 = identical.  Correlates with human scores
                     better than SSIM on the standard IQA databases, and needs no learned weights.
    lpips_model()    LPIPS (Zhang et al. 2018) with the AlexNet backbone, if `pip install lpips` worked and
                     torchvision can load its ImageNet weights (that needs internet the first time); else None.
All take uint8 RGB arrays of the same size.
"""
from __future__ import annotations

import cv2
import numpy as np

_W = np.array([0.0448, 0.2856, 0.3001, 0.2363, 0.1333])
_C1, _C2 = (0.01 * 255) ** 2, (0.03 * 255) ** 2


def _luma(rgb):
    rgb = rgb.astype(np.float64)
    return 0.299 * rgb[..., 0] + 0.587 * rgb[..., 1] + 0.114 * rgb[..., 2]


def _ssim_cs(x, y):
    g = lambda z: cv2.GaussianBlur(z, (11, 11), 1.5, borderType=cv2.BORDER_REFLECT)  # noqa: E731
    mx, my = g(x), g(y)
    sxx, syy, sxy = g(x * x) - mx * mx, g(y * y) - my * my, g(x * y) - mx * my
    cs = (2 * sxy + _C2) / (sxx + syy + _C2)
    l = (2 * mx * my + _C1) / (mx * mx + my * my + _C1)  # noqa: E741
    return float((l * cs).mean()), float(cs.mean())


def ms_ssim(a: np.ndarray, b: np.ndarray) -> float:
    x, y = _luma(a), _luma(b)
    vals = []
    for s in range(5):
        ss, cs = _ssim_cs(x, y)
        vals.append(ss if s == 4 else cs)
        if s < 4:
            x = cv2.resize(x, (x.shape[1] // 2, x.shape[0] // 2), interpolation=cv2.INTER_AREA)
            y = cv2.resize(y, (y.shape[1] // 2, y.shape[0] // 2), interpolation=cv2.INTER_AREA)
    vals = np.clip(np.array(vals), 1e-8, None)
    return float(np.prod(vals ** _W))


def gmsd(a: np.ndarray, b: np.ndarray) -> float:
    x, y = _luma(a), _luma(b)
    k = np.ones((2, 2)) / 4.0
    x = cv2.filter2D(x, -1, k)[::2, ::2]
    y = cv2.filter2D(y, -1, k)[::2, ::2]
    hx = np.array([[1, 0, -1], [1, 0, -1], [1, 0, -1]], float) / 3.0
    gm = lambda z: np.sqrt(cv2.filter2D(z, -1, hx) ** 2 + cv2.filter2D(z, -1, hx.T) ** 2)  # noqa: E731
    m1, m2 = gm(x), gm(y)
    gms = (2 * m1 * m2 + 170.0) / (m1 ** 2 + m2 ** 2 + 170.0)
    return float(gms.std())


def lpips_model():
    """An LPIPS scorer f(a, b) -> distance (lower is better), or None when it cannot be built here."""
    try:
        import lpips
        import torch
        net = lpips.LPIPS(net="alex", verbose=False).eval()
    except Exception:  # noqa: BLE001  (no package, or no ImageNet weights without internet)
        return None

    def f(a, b):
        t = lambda z: torch.from_numpy(z.astype(np.float32) / 127.5 - 1.0).permute(2, 0, 1)[None]  # noqa: E731
        with torch.no_grad():
            return float(net(t(a), t(b)))
    return f
