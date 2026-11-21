"""The systems compared in the experiments (research plan, Section 8) and the run-time policy (contribution C4).

    s0_setting(context)       the team's threshold controller (scripts/run_adaptive_end_to_end.py), unchanged
    context_of(net)           nominal context of a configured network: rate, one-way delay, loss
    nearest(context)          the stored network closest to a measured context
    Policy                    stored exact fronts; choose() returns the setting for a context and a requirement
"""
from __future__ import annotations

import numpy as np

from . import level1 as L1, netsim as N

S0_TRANSPORT = dict(payload=1033, window=1, retries=1, timeout_ms=500.0)   # run_adaptive_end_to_end.py


def context_of(net) -> dict:
    """What a sender is told (or measures) about a link.  For the unstable link the rate is the time average."""
    n = N.network(net)
    rate = n["rateMbps"]
    if n.get("unLowMbps"):
        rate = 0.5 * (n["unLowMbps"] + n["unHighMbps"])
    if n.get("cross", "none") == "udp":
        rate *= 1.0 - n.get("crossLoad", 0.0)            # what the cross-traffic leaves on average
    return dict(rate_mbps=float(rate), delay_ms=float(n["delayMs"]), loss=float(n.get("geMeanLoss", n.get("loss", 0.0))))


def s0_setting(context: dict) -> dict:
    """The team's adaptive decision engine: three hand-set operating points, hybrid repair at the receiver."""
    bw, delay, per = context["rate_mbps"], context["delay_ms"], context["loss"]
    if bw >= 5.0 and delay < 30.0 and per < 0.01:
        q, r = 90, 1.0
    elif bw >= 1.0 and delay < 80.0 and per < 0.03:
        q, r = 70, 0.75
    else:
        q, r = 45, 0.5
    return dict(q=q, r=r, receiver="hybrid", **S0_TRANSPORT)


def distance(a: dict, b: dict) -> float:
    """Distance between two contexts: log-ratios of rate and delay, and of loss floored at 0.2%."""
    lo = lambda v: np.log(max(v, 0.002))  # noqa: E731
    return float(np.sqrt(np.log(a["rate_mbps"] / b["rate_mbps"]) ** 2 + np.log(a["delay_ms"] / b["delay_ms"]) ** 2
                         + (0.5 * (lo(a["loss"]) - lo(b["loss"]))) ** 2))


def nearest(context: dict, names=None) -> str:
    names = names or [n for n, v in N.networks().items() if v.get("role") == "optimise"]
    return min(names, key=lambda n: distance(context, context_of(n)))


def guarded_deadline(context: dict, net: str, deadline_ms: float | None) -> float | None:
    """Slow-link guard: the deadline to plan with on the matched stored network when the measured link is slower
    than that network.  The time budget shrinks by the throughput ratio rate x (1 - loss) and by the extra round
    trip; it never grows, so a link that is better than its match is planned for as if it were the match.  On a
    stored network itself the deadline is unchanged."""
    if deadline_ms is None:
        return None
    ref = context_of(net)
    thr = lambda c: c["rate_mbps"] * (1.0 - min(c["loss"], 0.5))  # noqa: E731
    f = max(1.0, thr(ref) / thr(context))
    extra = 2.0 * max(0.0, context["delay_ms"] - ref["delay_ms"])
    return max(0.0, (deadline_ms - extra) / f)


class Policy:
    """The stored fronts (outputs/policy/policy_table.json), one per optimised network."""

    def __init__(self, table: dict | None = None):
        self.fronts = table or L1.load_policy()

    def choose(self, context: dict, mode: str = "balanced", deadline_ms: float | None = None,
               min_ssim: float | None = None, max_bpp: float | None = None, guard: bool = True) -> dict:
        """Setting for a measured context.  If the requirement cannot be met on the matched network, the point
        closest to meeting it is returned with met=False (fastest point for a deadline, best quality otherwise).
        guard: plan with guarded_deadline when the measured link is slower than its match."""
        net = nearest(context, list(self.fronts))
        front = self.fronts[net]
        plan = guarded_deadline(context, net, deadline_ms) if guard else deadline_ms
        p = L1.pick(front, mode, deadline_ms=plan, min_ssim=min_ssim, max_bpp=max_bpp)
        met = p is not None
        if p is None:
            p = min(front, key=lambda x: x["t95_ms"]) if deadline_ms is not None else max(front, key=lambda x: x["exp_ssim"])
        return dict(p, network=net, met=met, planned_deadline_ms=plan)


def best_fixed(requirements: dict, profile: str = "sandbox") -> dict:
    """The best single non-adaptive setting (H4's baseline): among the settings that meet every listed network's
    requirement {name: (deadline_ms, max_bpp)} on the optimisation images, the one with the highest mean expected
    SSIM over those networks.  If no setting meets all of them, the one that meets the most, then best SSIM."""
    cache = _cache(profile)
    ok, ssim = 0, 0.0
    for name, (deadline, bpp) in requirements.items():
        ev = L1.evaluate(cache, _table(name))
        ok = ok + ((ev["t95_ms"] <= deadline) & (ev["wire_bpp"] <= bpp)).astype(int)
        ssim = ssim + ev["exp_ssim"] / len(requirements)
    score = ok * 10.0 + ssim                                           # meeting a requirement outranks any SSIM
    flat = int(np.argmax(score))
    p = L1.decode_index([flat], _table(next(iter(requirements))))[0]
    return dict(p, mean_exp_ssim=float(ssim.ravel()[flat]), requirements_met=int(ok.ravel()[flat]),
                requirements=len(requirements))


# ---------------------------------------------------------------------------------- content-aware choice
_TABLES, _CACHES = {}, {}


def _table(name):
    from . import tables as T
    if name not in _TABLES:
        _TABLES[name] = T.Table(name)
    return _TABLES[name]


def _cache(profile):
    if profile not in _CACHES:
        _CACHES[profile] = L1.ImageCache.load(profile)
    return _CACHES[profile]


def image_sizes(img: np.ndarray) -> np.ndarray:
    """JPEG bytes of this image at every (q, r) of the Level-1 grid: what the sender can measure before sending."""
    import cv2

    from . import jpegslices as J, pipeline as P
    H, W = img.shape[:2]
    out = np.empty((len(L1.QG), len(L1.RG)))
    for b, r in enumerate(L1.RG):
        w, h = P.lowres_size(W, H, float(r))
        small = img if (w, h) == (W, H) else cv2.resize(img, (w, h), interpolation=cv2.INTER_AREA)
        for a, q in enumerate(L1.QG):
            out[a, b] = len(J.encode(small, int(q)))
    return out


def choose_for_image(img: np.ndarray, context: dict, mode: str = "deadline", deadline_ms: float | None = None,
                     max_bpp: float | None = None, min_ssim: float | None = None, profile: str = "sandbox",
                     sizes: np.ndarray | None = None, guard: bool = True) -> dict:
    """Content-aware choice over all 99,144 Level-1 settings for one image: completion probability, tail time and
    wire bytes come from the matched network's transfer table at this image's own file sizes; expected quality
    per (q, r, receiver) comes from the image cache.  Same modes as level1.pick; guard as in Policy.choose."""
    net = nearest(context, list(L1.load_policy()))
    table, cache = _table(net), _cache(profile)
    if guard:
        deadline_ms = guarded_deadline(context, net, deadline_ms)
    H, W = img.shape[:2]
    px = float(H * W)
    sizes = image_sizes(img) if sizes is None else sizes
    st = table.stats(sizes)                                            # (Q, R, P, W, T)
    ssim = cache.ssim.mean(0)                                          # (Q, R, E)
    cpu = (cache.cpu_ms / (cache.pixels[:, None, None, None] / 1e6)).mean(0) * px / 1e6
    p_ok = st["p_ok"][:, :, None]                                      # (Q, R, 1, P, W, T)
    exp = p_ok * ssim[:, :, :, None, None, None]
    t95 = st["t95"][:, :, None] + cpu[:, :, :, None, None, None]
    bpp = np.broadcast_to(st["wire"][:, :, None] * 8.0 / px, exp.shape)
    ok = np.ones(exp.shape, bool)
    if deadline_ms is not None:
        ok &= t95 <= deadline_ms
    if max_bpp is not None:
        ok &= bpp <= max_bpp
    if min_ssim is not None:
        ok &= exp >= min_ssim
    met = bool(ok.any())
    if not met:
        ok = np.ones(exp.shape, bool)
        score = -t95 if deadline_ms is not None else exp
    elif mode == "quality":
        score = -(bpp + 1e-9 * t95)
    elif mode == "deadline":
        score = exp - 1e-6 * bpp
    else:                                                              # balanced: closest to the ideal point
        F = np.stack([1 - exp, np.log(t95), np.log(bpp)], -1)
        lo, span = F.reshape(-1, 3).min(0), np.ptp(F.reshape(-1, 3), 0) + 1e-12
        score = -(((F - lo) / span) ** 2).sum(-1)
    flat = int(np.argmax(np.where(ok, score, -np.inf)))
    a, b, e, pi, wi, ti = np.unravel_index(flat, exp.shape)
    return dict(q=int(L1.QG[a]), r=float(L1.RG[b]), receiver=L1.ENH[e], payload=int(table.payloads[pi]),
                window=int(table.windows[wi]), retries=int(table.retries[ti]), exp_ssim=float(exp[a, b, e, pi, wi, ti]),
                t95_ms=float(t95[a, b, e, pi, wi, ti]), wire_bpp=float(bpp[a, b, e, pi, wi, ti]), file_bytes=int(sizes[a, b]),
                network=net, met=met)
