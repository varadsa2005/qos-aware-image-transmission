"""Level 2 of the recommended optimiser: the coupled problem (research plan, Section 6A).

With a decode deadline, the receiver uses whatever has arrived: a prefix of a progressive JPEG, the slices of a
restart-marker JPEG, or the top rows of a baseline one.  Image quality then depends on which packets were lost
and when, so a setting can only be scored by sending the images through NS-3 and decoding what arrived.
That costs seconds per setting and the space has 6.6 million settings: this is where search is needed.

Decision (9 variables, all discrete):
    q, r               sender, on the Level-1 grid (18 x 17)
    layout             base | prog (progressive scans) | k1 | k2 | k4 (restart marker every 1, 2 or 4 MCU rows)
    order              slice order for k-layouts: seq | spread
    receiver           none | classical | hybrid | hybrid+ (SliceNet on lost slices, then hybrid)
    payload, window, retries      transport (3 x 9 x 4)
    m                  decode deadline as a multiple of the file's ideal transfer time: 1.5, 2, 3, 5, none
Objectives (minimised) on a fixed set of images and seeds (sample-average problem, so evaluations repeat exactly):
    f1 = 1 - mean SSIM of the repaired image against the original (0 if the JPEG header never arrives)
    f2 = 95th percentile of the time the receiver stops waiting + mean receiver CPU time     (ms)
    f3 = mean wire bits per pixel sent before the receiver stops
Constraint: the JPEG header arrives in time in at least 95% of the transfers.
"""
from __future__ import annotations

import json
import tempfile
from pathlib import Path

import cv2
import numpy as np

from . import conceal as K, config as C, jpegslices as J, netsim as N, pipeline as P
from . import level1 as L1, tables as T

RECEIVERS = ("none", "classical", "hybrid", "hybrid+")
LAYOUTS = ("base", "prog", "k1", "k2", "k4")
SPACE = [("q", list(L1.QG), "ord"), ("r", list(L1.RG), "ord"), ("layout", list(LAYOUTS), "cat"),
         ("order", ["seq", "spread"], "cat"), ("receiver", list(RECEIVERS), "cat"),
         ("payload", list(T.PAYLOADS), "ord"), ("window", list(T.WINDOWS), "ord"), ("retries", list(T.RETRIES), "ord"),
         ("m", [1.5, 2.0, 3.0, 5.0, None], "ord")]
NAMES = [s[0] for s in SPACE]
SIZES = np.array([len(s[1]) for s in SPACE])
CAT_DIMS = [i for i, s in enumerate(SPACE) if s[2] == "cat" and len(s[1]) > 2]
MIN_DECODABLE = 0.95
PENALTY = np.array([1.0, 1e6, 1e3])            # objectives reported for an infeasible setting
_LAYOUT, _ORDER, _RECEIVER = NAMES.index("layout"), NAMES.index("order"), NAMES.index("receiver")


def sliced(layout: str) -> bool:
    return layout[0] == "k"


def to_setting(idx) -> dict:
    return {name: vals[int(i)] for (name, vals, _), i in zip(SPACE, idx)}


def to_index(setting: dict) -> np.ndarray:
    out = []
    for name, vals, _ in SPACE:
        v = setting[name]
        if name == "r":
            out.append(int(np.argmin(np.abs(np.array(vals) - v))))
        else:
            out.append(vals.index(v))
    return np.array(out)


def canonical(idx) -> tuple:
    """Settings that behave identically share one key: slice order and SliceNet only exist for k-layouts."""
    idx = [int(i) for i in idx]
    if not sliced(LAYOUTS[idx[_LAYOUT]]):
        idx[_ORDER] = 0
        if RECEIVERS[idx[_RECEIVER]] == "hybrid+":
            idx[_RECEIVER] = RECEIVERS.index("hybrid")
    return tuple(idx)


def cost_model(profile="sandbox") -> dict:
    """Receiver CPU time per megapixel of output, from the Level-1 cache (one thread)."""
    c = L1.ImageCache.load(profile)
    per_mp = (c.cpu_ms / (c.pixels[:, None, None, None] / 1e6)).mean((0, 1, 2))
    timing = C.OUT / "slicenet" / "training.json"                      # measured by scripts/train_slicenet.py
    extra = json.load(open(timing)).get("cost_ms_per_mp", {}) if timing.exists() else {}
    return {"none": float(per_mp[0]), "classical": float(per_mp[1]), "hybrid": float(per_mp[2]),
            "hybrid+": float(per_mp[2]), "conceal_per_mp": float(extra.get("conceal_per_mp", 6.0)),
            "slicenet_per_mp": float(extra.get("slicenet_per_mp", 60.0))}


class Evaluator:
    """Scores settings on one network.  images: list of (id, RGB array).  Results are cached, so repeated
    settings are free and every optimiser sees the same deterministic problem."""

    def __init__(self, net_name, images, seeds=(1, 2, 3, 4), costs: dict | None = None, strict: bool = False):
        from . import systems
        self.net = N.network(net_name)
        self.rate_bps = (systems.context_of(net_name)["rate_mbps"] if isinstance(net_name, str) else self.net["rateMbps"]) * 1e6
        self.images = images
        self.seeds = tuple(seeds)
        self.costs = costs or cost_model()
        self.strict = strict                     # True: an incomplete baseline image scores 0 (complete-or-fail)
        self._enc, self._pkt, self._sim, self._full, self._res = {}, {}, {}, {}, {}
        self.evaluations = 0
        self.transfers = 0
        self.keep = None                         # {(image, q, r): []} collects repaired outputs for figures
        from .enhance import enhance
        self._enhance = enhance

    # ------------------------------------------------------------------ pieces, all cached
    def _encoded(self, i, q, r, layout):
        key = (i, q, r, layout)
        if key not in self._enc:
            img = self.images[i][1]
            H, W = img.shape[:2]
            w, h = P.lowres_size(W, H, r)
            small = img if (w, h) == (W, H) else cv2.resize(img, (w, h), interpolation=cv2.INTER_AREA)
            if layout == "prog":
                self._enc[key] = J.parse_progressive(J.encode(small, q, progressive=True))
            else:
                self._enc[key] = J.parse(J.encode(small, q, int(layout[1:]) if sliced(layout) else 0))
            if len(self._enc) > 4000:
                self._enc.pop(next(iter(self._enc)))
        return self._enc[key]

    def _packets(self, i, q, r, layout, payload, order):
        key = (i, q, r, layout, payload, order)
        if key not in self._pkt:
            self._pkt[key] = J.packetise(self._encoded(i, q, r, layout), payload, order)
            if len(self._pkt) > 4000:
                self._pkt.pop(next(iter(self._pkt)))
        return self._pkt[key]

    def _simulate(self, s: dict):
        """NS-3 for every (image, seed) of one setting, in a single process."""
        keys = [(i, s["q"], s["r"], s["layout"], s["payload"], s["order"], s["window"], s["retries"], seed)
                for i in range(len(self.images)) for seed in self.seeds]
        todo = [k for k in keys if k not in self._sim]
        if todo:
            with tempfile.TemporaryDirectory() as td:
                rows = []
                for n, key in enumerate(todo):
                    i, q, r, layout, payload, order, window, retries, seed = key
                    pk = self._packets(i, q, r, layout, payload, order)
                    plan = Path(td) / f"plan_{i}.txt"
                    if not plan.exists():
                        N.write_plan(plan, pk.plan)
                    rows.append(dict(bytes=len(pk.stream), payload=payload, window=window, retries=retries, run=seed,
                                     plan=str(plan), report=str(Path(td) / f"rep_{n}.txt")))
                df = N.sweep(self.net, rows, workers=1)
                for n, key in enumerate(todo):
                    rep = N.read_report(rows[n]["report"])
                    self._sim[key] = N.Transfer(
                        total=int(df.total[n]), delivered=int(df.delivered[n]), complete=bool(df.complete[n]),
                        sender_ms=float(df.sender_ms[n]), rx_complete_ms=float(df.rx_complete_ms[n]),
                        wire_bytes=int(df.wire_bytes[n]), ack_bytes=int(df.ack_bytes[n]),
                        transmissions=int(df.transmissions[n]), gave_up=int(df.gave_up[n]), **rep)
                self.transfers += len(todo)
            if len(self._sim) > 60000:
                for k in list(self._sim)[:20000]:
                    del self._sim[k]
        return [self._sim[k] for k in keys]

    def _score(self, i, s, rgb_dec, lost):
        """Repair and score one received image: (SSIM, PSNR) against the original."""
        img = self.images[i][1]
        H, W = img.shape[:2]
        rec = s["receiver"]
        if lost is not None and lost.any():
            rgb_dec = K.repair(rgb_dec, lost, s["q"], "slicenet" if rec == "hybrid+" else "linear")
        method = "hybrid" if rec == "hybrid+" else rec
        out = self._enhance(rgb_dec, q=int(s["q"]), r=float(s["r"]), out_size=(W, H), bgr=False, method=method)
        if self.keep is not None and (i, s["q"], s["r"]) in self.keep:
            self.keep[(i, s["q"], s["r"])].append(out)
        return P.ssim_rgb(img, out), P.psnr(img, out)

    def _cpu_ms(self, i, s, lost_any, dec_shape):
        img = self.images[i][1]
        ms = self.costs[s["receiver"]] * img.shape[0] * img.shape[1] / 1e6
        if lost_any:
            mp = dec_shape[0] * dec_shape[1] / 1e6
            ms += self.costs["conceal_per_mp"] * mp + (self.costs["slicenet_per_mp"] * mp if s["receiver"] == "hybrid+" else 0.0)
        return ms

    def _full_score(self, i, s):
        """Score of the complete image; the same for every layout, because they carry the same coefficients."""
        fk = (i, s["q"], s["r"], "hybrid" if s["receiver"] == "hybrid+" else s["receiver"])
        if fk not in self._full:
            base = self._encoded(i, s["q"], s["r"], "base")
            rgb, _ = J.decode_partial(base, np.ones(base.n, bool))
            self._full[fk] = self._score(i, s, rgb, None)
        return self._full[fk]

    def deadline_ms(self, pk: J.Packets, m) -> float | None:
        """m times the time the stream needs at the link's nominal rate, plus one propagation delay."""
        if m is None:
            return None
        wire = len(pk.stream) + len(pk.plan) * (N.DATA_HDR + N.LOWER)
        return float(m) * (wire * 8.0 / self.rate_bps * 1000.0 + self.net["delayMs"])

    # ------------------------------------------------------------------ one setting
    def evaluate(self, setting: dict, deadline_ms: float | None = None, strict: bool | None = None) -> dict:
        """deadline_ms: an absolute requirement that replaces the setting's own deadline m.
        strict: True scores an incomplete baseline image as 0 (complete-or-fail receiver)."""
        strict = self.strict if strict is None else strict
        idx = canonical(to_index(setting))
        key = idx if (deadline_ms is None and not strict) else idx + (deadline_ms, strict)
        if key in self._res:
            return self._res[key]
        s = to_setting(idx)
        sims = self._simulate(s)
        layout = s["layout"]
        ssim, psnr, end, bpp, cpu, dec_ok, complete = [], [], [], [], [], [], []
        n = 0
        for i in range(len(self.images)):
            img = self.images[i][1]
            p = self._encoded(i, s["q"], s["r"], layout)
            pk = self._packets(i, s["q"], s["r"], layout, s["payload"], s["order"])
            D = deadline_ms if deadline_ms is not None else self.deadline_ms(pk, s["m"])
            for _seed in self.seeds:
                t = sims[n]
                n += 1
                got = t.arrived_by(D)
                header_ok, have = J.receive(pk, got)
                end.append(t.end_ms(D))
                bpp.append(t.wire_bytes_by(D) * 8.0 / (img.shape[0] * img.shape[1]))
                dec_ok.append(header_ok)
                complete.append(bool(have.all()) and header_ok)
                if not header_ok or (strict and not have.all() and layout == "base"):
                    sp, c = (0.0, 0.0), 0.0
                elif have.all():
                    sp, c = self._full_score(i, s), self._cpu_ms(i, s, False, (p.height, p.width))
                elif sliced(layout):
                    rgb, lost = J.decode_partial(p, have)
                    sp, c = self._score(i, s, rgb, lost), self._cpu_ms(i, s, True, (p.height, p.width))
                elif layout == "prog":
                    rgb, _ = J.decode_progressive(p, J.prefix_bytes(pk, got))
                    sp, c = self._score(i, s, rgb, None), self._cpu_ms(i, s, False, (p.height, p.width))
                else:
                    rgb, lost = J.decode_prefix(p, J.prefix_bytes(pk, got))
                    sp, c = self._score(i, s, rgb, lost), self._cpu_ms(i, s, True, (p.height, p.width))
                ssim.append(sp[0])
                psnr.append(sp[1])
                cpu.append(c)
        decodable = float(np.mean(dec_ok))
        f = np.array([1.0 - float(np.mean(ssim)), float(np.percentile(end, 95) + np.mean(cpu)), float(np.mean(bpp))])
        res = dict(setting=s, f=f, feasible=decodable >= MIN_DECODABLE, decodable=decodable,
                   complete=float(np.mean(complete)), ssim=np.array(ssim), psnr=np.array(psnr), end_ms=np.array(end),
                   bpp=np.array(bpp), cpu_ms=np.array(cpu))
        self._res[key] = res
        self.evaluations += 1
        return res

    def evaluate_legacy(self, q: int, r: float, receiver: str = "hybrid", payload: int = 1033, retries: int = 1,
                        timeout_ms: float = 500.0, deadline_ms: float | None = None) -> dict:
        """The team's transfer (S0): the plain JPEG in equal packets, stop-and-wait, fixed timeout, and an image
        that either arrives whole or not at all."""
        key = ("legacy", int(q), float(r), receiver, int(payload), int(retries), float(timeout_ms), deadline_ms)
        if key in self._res:
            return self._res[key]
        s = dict(q=int(q), r=float(r), receiver=receiver)
        parsed = [self._encoded(i, s["q"], s["r"], "base") for i in range(len(self.images))]
        rows = [(len(p.data), payload, 1, retries, seed) for p in parsed for seed in self.seeds]
        df = N.sweep(self.net, rows, legacy=True, timeout_ms=timeout_ms, workers=1)
        self.transfers += len(rows)
        ssim, psnr, end, bpp, cpu, ok = [], [], [], [], [], []
        n = 0
        for i, p in enumerate(parsed):
            img = self.images[i][1]
            for _seed in self.seeds:
                done, t_rx, t_snd, wire = bool(df.complete[n]), float(df.rx_complete_ms[n]), float(df.sender_ms[n]), float(df.wire_bytes[n])
                n += 1
                on_time = done and (deadline_ms is None or t_rx <= deadline_ms)
                ok.append(on_time)
                if on_time:
                    sp = self._full_score(i, s)
                    ssim.append(sp[0])
                    psnr.append(sp[1])
                    cpu.append(self._cpu_ms(i, s, False, (p.height, p.width)))
                    end.append(t_rx)
                else:
                    ssim.append(0.0)
                    psnr.append(0.0)
                    cpu.append(0.0)
                    end.append(t_snd if deadline_ms is None else deadline_ms)
                    if deadline_ms is not None:
                        wire *= min(1.0, deadline_ms / max(t_snd, 1e-9))     # stop-and-wait sends at a steady pace
                bpp.append(wire * 8.0 / (img.shape[0] * img.shape[1]))
        f = np.array([1.0 - float(np.mean(ssim)), float(np.percentile(end, 95) + np.mean(cpu)), float(np.mean(bpp))])
        res = dict(setting=dict(s, payload=payload, window=1, retries=retries, legacy=True), f=f, feasible=True,
                   decodable=float(np.mean(ok)), complete=float(np.mean(ok)), ssim=np.array(ssim), psnr=np.array(psnr),
                   end_ms=np.array(end), bpp=np.array(bpp), cpu_ms=np.array(cpu))
        self._res[key] = res
        return res

    def objective(self, idx) -> np.ndarray:
        """Index vector -> objectives; an infeasible setting gets the penalty point (dominated by every feasible one)."""
        r = self.evaluate(to_setting(idx))
        return r["f"] if r["feasible"] else PENALTY.copy()


def images_for(profile="sandbox", split="optimisation", per_source=None, seed=C.MASTER_SEED):
    """A small, mixed set of images for Level 2: per_source = {'kodak': 2, ...} (default 2 Kodak, 3 BSDS, 3 COCO)."""
    from . import datasets as D
    per_source = per_source or {"kodak": 2, "bsds500_train": 3, "coco128": 3}
    rng = np.random.default_rng(seed + 31)
    out = []
    for source, n in per_source.items():
        rows = D.images(split, profile, source=source)
        pick = rng.choice(len(rows), size=min(n, len(rows)), replace=False)
        out += [(rows.loc[j, "id"], D.load(rows.loc[j])) for j in sorted(pick)]
    return out


def level1_as_level2(point: dict) -> dict:
    """A Level-1 policy point as a Level-2 setting: baseline layout, no deadline."""
    return dict(q=point["q"], r=point["r"], layout="base", order="seq", receiver=point["receiver"],
                payload=point["payload"], window=point["window"], retries=point["retries"], m=None)


def result_row(r: dict) -> dict:
    """One evaluation as plain Python values (JSON-ready)."""
    s = {k: (v.item() if hasattr(v, "item") else v) for k, v in r["setting"].items()}
    if "m" in s and s["m"] is None:
        s["m"] = "none"
    return dict(**s, f1=float(r["f"][0]), f2=float(r["f"][1]), f3=float(r["f"][2]), feasible=bool(r["feasible"]),
                decodable=float(r["decodable"]), complete=float(r["complete"]),
                ssim=float(np.mean(r["ssim"])), psnr=float(np.mean(r["psnr"])))


def save_results(path, ev: Evaluator):
    """Every plain Level-2 evaluation (no absolute deadline, lenient receiver)."""
    json.dump([result_row(r) for key, r in ev._res.items() if len(key) == len(SPACE)], open(path, "w"))
