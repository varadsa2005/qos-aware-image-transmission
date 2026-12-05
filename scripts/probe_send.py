"""Send ONE image when the sender does NOT know the network: it measures the link by sending probe packets first.

    python scripts/probe_send.py --image path/to/photo.png --link poor
    python scripts/probe_send.py --image path/to/photo.png --rate 0.8 --delay 120 --loss 0.02
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from smartqos_dl import config as C, netsim as N, pipeline as P, systems as S  # noqa: E402
import demo_e2e as D  # noqa: E402

PROBE_PACKETS, PROBE_PAYLOAD = 32, 500
PRIOR_LOSS, PRIOR_WEIGHT = 0.02, 32


def measure(link, run):
    m = N.probe(link, packets=PROBE_PACKETS, payload=PROBE_PAYLOAD, run=run)
    lost = round(m["loss"] * PROBE_PACKETS)
    loss = (lost + PRIOR_LOSS * PRIOR_WEIGHT) / (PROBE_PACKETS + PRIOR_WEIGHT)
    rate = m["rate_mbps"]
    if not np.isfinite(rate) or rate <= 0:
        rate = min(S.context_of(n)["rate_mbps"] for n in N.networks() if N.networks()[n].get("role") == "optimise")
    delay = m["one_way_ms"] if np.isfinite(m["one_way_ms"]) else 150.0
    return m, dict(rate_mbps=float(rate), delay_ms=float(delay), loss=float(loss))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--image", required=True)
    ap.add_argument("--link", default=None)
    ap.add_argument("--rate", type=float)
    ap.add_argument("--delay", type=float)
    ap.add_argument("--loss", type=float, default=0.0)
    ap.add_argument("--run", type=int, default=1)
    ap.add_argument("--deadline-ms", type=float, default=None)
    ap.add_argument("--max-bpp", type=float, default=None)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()

    if a.rate and a.delay:
        link = dict(role="custom", rateMbps=a.rate, delayMs=a.delay, loss=a.loss, lossUnit="packet", stopS=3600.0)
        label = f"custom {a.rate} Mbps, {a.delay} ms, {a.loss:.1%} loss"
    else:
        link, label = a.link or "poor", a.link or "poor"
    img = P.load_rgb(C.kodak_path(int(a.image)) if a.image.isdigit() else Path(a.image).expanduser())
    H, W = img.shape[:2]
    print(f"image {W}x{H}; simulated link (hidden from the sender): {label}\n")

    m, ctx = measure(link, a.run)
    print(f"1. PROBE  {PROBE_PACKETS} packets x {PROBE_PAYLOAD} B")
    print(f"   raw: rate {m['rate_mbps']:.3f} Mbps, one-way {m['one_way_ms']:.1f} ms, loss {m['loss']:.1%}")
    print(f"   used: rate {ctx['rate_mbps']:.3f} Mbps, delay {ctx['delay_ms']:.1f} ms, loss {ctx['loss']:.2%}")

    match = S.nearest(ctx, [n for n, v in N.networks().items() if v.get("role") == "optimise"])
    s0_ref = json.load(open(C.OUT / "level1" / "summary.json"))["networks"][match]["s0"]
    deadline = a.deadline_ms or float(s0_ref["t95_ms"])
    budget = a.max_bpp or float(s0_ref["wire_bpp"])
    pick = S.choose_for_image(img, ctx, "deadline", deadline_ms=deadline, max_bpp=budget)
    print(f"\n2. DECIDE matched stored network: {match}; deadline {deadline:.0f} ms, budget {budget:.3f} bpp")
    print(f"   q={pick['q']} r={pick['r']} receiver={pick['receiver']} payload={pick['payload']} "
          f"window={pick['window']} retries={pick['retries']}  (predicted SSIM {pick['exp_ssim']:.3f}, "
          f"t95 {pick['t95_ms']:.0f} ms, {pick['wire_bpp']:.3f} bpp, met={pick['met']})")

    out, ss, when, bits = D.policy(img, link, pick, deadline, a.run)
    print(f"\n3. SEND   proposed system: {when}, {bits:.3f} wire bpp -> SSIM {ss:.4f}  PSNR {P.psnr(img, out):.2f} dB")

    s0_out, s0_ss, s0_when, s0_bits, s0 = D.team(img, link, deadline, a.run)
    print(f"4. S0     team system (q{s0['q']} r{s0['r']}, stop-and-wait): {s0_when}, {s0_bits:.3f} wire bpp -> SSIM {s0_ss:.4f}")

    out_path = Path(a.out).expanduser() if a.out else C.OUT / "figures" / "probe_send_received.png"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    strip = np.concatenate([D.label(img, "original"), D.label(s0_out, f"S0: SSIM {s0_ss:.3f}"),
                            D.label(out, f"proposed: SSIM {ss:.3f}")], 1)
    Image.fromarray(strip).save(out_path)
    print(f"\nsaved {out_path}")


if __name__ == "__main__":
    main()
