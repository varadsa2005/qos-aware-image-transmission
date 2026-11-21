"""Level 1 of the recommended optimiser: exact enumeration (research plan, Section 6A).

With complete-or-fail delivery the problem decomposes: an image setting reaches the network only through the
file size, so every combination of sender, transport and receiver settings is scored from two measured
tables, the image cache (scripts/build_image_cache.py) and the NS-3 transfer table (scripts/build_tables.py).
Nothing is searched and nothing is interpolated between image settings.

Decision: q (18 values), r (17), receiver (none, classical, hybrid), payload (3), window (9), retries (4)
          = 99,144 settings per network.
Objectives, all minimised, means over the optimisation images:
    f1 = 1 - E[SSIM]            a failed transfer scores 0
    f2 = 95th-percentile end time of the transfer over seeds + receiver CPU time           (ms)
    f3 = wire bits per pixel    headers and retransmissions included
"""
from __future__ import annotations

import json
from dataclasses import dataclass

import numpy as np

from . import config as C, pareto as PF, tables as T

QG = np.arange(10, 96, 5)
RG = np.round(np.arange(0.20, 1.0001, 0.05), 2)
ENH = ("none", "classical", "hybrid")
VARS = ("q", "r", "receiver", "payload", "window", "retries")


@dataclass
class ImageCache:
    ids: np.ndarray
    pixels: np.ndarray        # (I,)
    nbytes: np.ndarray        # (I, Q, R)
    ssim: np.ndarray          # (I, Q, R, E)
    psnr: np.ndarray
    cpu_ms: np.ndarray

    @classmethod
    def load(cls, profile="sandbox", split="optimisation"):
        name = f"image_cache_{profile}.npz" if split == "optimisation" else f"image_cache_{profile}_{split}.npz"
        path = C.OUT / "cache" / name
        if not path.exists():
            raise FileNotFoundError(f"{path} not found: run  python scripts/build_image_cache.py --profile {profile}")
        z = np.load(path)
        assert (z["q"] == QG).all() and np.allclose(z["r"], RG), "cache grid differs from level1.QG / RG"
        return cls(z["ids"], z["pixels"], z["bytes"], z["ssim"], z["psnr"], z["cpu_ms"])

    def subset(self, idx):
        return ImageCache(self.ids[idx], self.pixels[idx], self.nbytes[idx], self.ssim[idx], self.psnr[idx],
                          self.cpu_ms[idx])


def evaluate(cache: ImageCache, table: T.Table) -> dict:
    """Every setting at once.  Arrays have axes (Q, R, E, P, W, T)."""
    st = table.stats(cache.nbytes)                                    # (I, Q, R, P, W, T)
    p_ok = st["p_ok"][:, :, :, None]                                  # (I, Q, R, 1, P, W, T)
    ssim = cache.ssim[..., None, None, None]                          # (I, Q, R, E, 1, 1, 1)
    exp_ssim = (p_ok * ssim).mean(0)
    t95 = st["t95"].mean(0)[:, :, None] + cache.cpu_ms.mean(0)[..., None, None, None]
    bpp = (st["wire"] * 8.0 / cache.pixels[:, None, None, None, None, None]).mean(0)[:, :, None]
    shape = exp_ssim.shape
    return dict(exp_ssim=exp_ssim, t95_ms=np.broadcast_to(t95, shape), wire_bpp=np.broadcast_to(bpp, shape),
                p_ok=np.broadcast_to(st["p_ok"].mean(0)[:, :, None], shape),
                file_bpp=np.broadcast_to((cache.nbytes * 8.0 / cache.pixels[:, None, None]).mean(0)[:, :, None, None, None, None], shape))


def objectives(ev: dict) -> np.ndarray:
    return np.stack([1.0 - ev["exp_ssim"].ravel(), ev["t95_ms"].ravel(), ev["wire_bpp"].ravel()], 1)


def decode_index(flat_idx, table: T.Table) -> list[dict]:
    shape = (len(QG), len(RG), len(ENH), len(table.payloads), len(table.windows), len(table.retries))
    out = []
    for a, b, e, p, w, t in zip(*np.unravel_index(np.asarray(flat_idx), shape)):
        out.append(dict(q=int(QG[a]), r=float(RG[b]), receiver=ENH[e], payload=int(table.payloads[p]),
                        window=int(table.windows[w]), retries=int(table.retries[t])))
    return out


def solve(cache: ImageCache, table: T.Table) -> dict:
    """Exact front for one network: settings, objectives and the reported quantities of each point."""
    ev = evaluate(cache, table)
    F = objectives(ev)
    idx = np.where(PF.nondominated3(F))[0]
    idx = idx[np.argsort(F[idx, 1])]
    pts = decode_index(idx, table)
    for k, i in enumerate(idx):
        pts[k].update(exp_ssim=float(ev["exp_ssim"].ravel()[i]), t95_ms=float(ev["t95_ms"].ravel()[i]),
                      wire_bpp=float(ev["wire_bpp"].ravel()[i]), p_ok=float(ev["p_ok"].ravel()[i]),
                      file_bpp=float(ev["file_bpp"].ravel()[i]))
    return dict(network=table.name, settings=int(len(F)), front=pts, F=F, front_idx=idx)


# ----------------------------------------------------------------------------------- policy
def pick(front: list[dict], mode: str = "balanced", deadline_ms: float | None = None,
         min_ssim: float | None = None, max_bpp: float | None = None) -> dict | None:
    """Choose one point of a stored front.
       deadline : highest expected SSIM with t95 <= deadline_ms (and wire_bpp <= max_bpp if given)
       quality  : fewest wire bits with expected SSIM >= min_ssim (and t95 <= deadline_ms if given)
       balanced : closest to the ideal point after normalising the three objectives"""
    ok = [p for p in front if (deadline_ms is None or p["t95_ms"] <= deadline_ms)
          and (max_bpp is None or p["wire_bpp"] <= max_bpp) and (min_ssim is None or p["exp_ssim"] >= min_ssim)]
    if not ok:
        return None
    if mode == "deadline":
        return max(ok, key=lambda p: (p["exp_ssim"], -p["wire_bpp"]))
    if mode == "quality":
        return min(ok, key=lambda p: (p["wire_bpp"], p["t95_ms"]))
    F = np.array([[1 - p["exp_ssim"], np.log(p["t95_ms"]), np.log(p["wire_bpp"])] for p in front])
    lo, span = F.min(0), np.ptp(F, 0) + 1e-12
    G = np.array([[1 - p["exp_ssim"], np.log(p["t95_ms"]), np.log(p["wire_bpp"])] for p in ok])
    return ok[int(np.argmin((((G - lo) / span) ** 2).sum(1)))]


def save_policy(fronts: dict, path=None):
    path = path or (C.OUT / "policy" / "policy_table.json")
    path.parent.mkdir(parents=True, exist_ok=True)
    json.dump({n: f["front"] for n, f in fronts.items()}, open(path, "w"))
    return path


def load_policy(path=None) -> dict:
    path = path or (C.OUT / "policy" / "policy_table.json")
    if not path.exists():
        raise FileNotFoundError(f"{path} not found: run  python scripts/optimize_level1.py")
    return json.load(open(path))
