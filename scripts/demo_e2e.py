"""Presentation demo: one image, one network, the team's system against the proposed one, through NS-3.

    S0                the team's controller: q and r from fixed thresholds, stop-and-wait, waits for the whole file
    S2 same budget    the content-aware policy's best setting for this image within S0's own deadline D and bit
                      budget B (transfer table at this image's own file sizes)
    S2 same time      the same within D, bits free
    tight deadline    D/4: S0 against the S2 same-budget setting sent as a progressive JPEG, decoded at D/4

D and B are S0's 95th-percentile time and wire bits per pixel on the optimisation images
(outputs/level1/summary.json).  Prints time, bits and quality for each and saves a 2 x 3 picture.

    python scripts/demo_e2e.py --network poor               # Kodak image 23, NS-3 run 1
    python scripts/demo_e2e.py --network moderate --image 5 --run 3
    python scripts/demo_e2e.py --network unstable --image path/to/photo.png
Writes outputs/figures/demo_e2e_<network>.png."""
import argparse
import io
import json
import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from smartqos_dl import config as C, jpegslices as J, netsim as N, pipeline as P, systems as S  # noqa: E402
from smartqos_dl.enhance import enhance  # noqa: E402


def small_of(img, r):
    H, W = img.shape[:2]
    w, h = P.lowres_size(W, H, r)
    return img if (w, h) == (W, H) else cv2.resize(img, (w, h), interpolation=cv2.INTER_AREA)


def finish(img, rgb, q, r, receiver):
    H, W = img.shape[:2]
    out = enhance(rgb, q=int(q), r=float(r), out_size=(W, H), bgr=False, method=receiver)
    return out, P.ssim_rgb(img, out)


def label(arr, text):
    im = Image.fromarray(arr)
    d = ImageDraw.Draw(im)
    d.rectangle([0, 0, im.width, 22], fill=(0, 0, 0))
    d.text((6, 5), text, fill=(255, 255, 255))
    return np.asarray(im)


def team(img, net, D, run):
    """S0 with a deadline: the image counts only if the whole file arrived by D."""
    W, H = img.shape[1], img.shape[0]
    s0 = S.s0_setting(S.context_of(net))
    data = J.encode(small_of(img, s0["r"]), s0["q"])
    t = N.transfer(data, net, payload=s0["payload"], window=1, retries=s0["retries"], legacy=True,
                   timeout_ms=s0["timeout_ms"], run=run)
    if t.complete and t.rx_complete_ms <= D:
        out, ss = finish(img, np.asarray(Image.open(io.BytesIO(t.received)).convert("RGB")), s0["q"], s0["r"], s0["receiver"])
        when = f"complete at {t.rx_complete_ms:.0f} ms"
    else:
        out, ss = np.full_like(img, 128), 0.0
        when = f"complete at {t.rx_complete_ms:.0f} ms, after D" if t.complete else f"gave up at {t.sender_ms:.0f} ms"
    bits = t.wire_bytes * 8 / (W * H)
    return out, ss, when, bits, s0


def policy(img, net, p, D, run, progressive=False):
    W, H = img.shape[1], img.shape[0]
    small = small_of(img, p["r"])
    parsed = J.parse_progressive(J.encode(small, p["q"], progressive=True)) if progressive else J.parse(J.encode(small, p["q"]))
    pk = J.packetise(parsed, p["payload"])
    t = N.transfer(pk.stream, net, payload=p["payload"], window=p["window"], retries=p["retries"], plan=pk.plan, run=run)
    got = t.arrived_by(D)
    hdr, have = J.receive(pk, got)
    if progressive and hdr:
        rgb, full = J.decode_progressive(parsed, J.prefix_bytes(pk, got))
        out, ss = finish(img, rgb, p["q"], p["r"], p["receiver"])
        when = "complete by D" if full else f"{100 * J.prefix_bytes(pk, got) / max(1, len(parsed.slices[0])):.0f}% of the detail scans by D"
    elif hdr and have.all():
        rgb, _ = J.decode_partial(parsed, np.ones(parsed.n, bool))
        out, ss = finish(img, rgb, p["q"], p["r"], p["receiver"])
        when = f"complete at {t.rx_complete_ms:.0f} ms"
    else:
        out, ss, when = np.full_like(img, 128), 0.0, "not complete by D"
    return out, ss, when, t.wire_bytes_by(D) * 8 / (W * H)


def policy_j2k(img, net, p, D, run):
    """JPEG 2000 upgrade: the whole file must arrive by D (no partial decoding)."""
    from smartqos_dl import j2k as K
    W, H = img.shape[1], img.shape[0]
    data = K.encode(img, p["k"], p["r"])
    t = N.transfer(data, net, payload=p["payload"], window=p["window"], retries=p["retries"], run=run)
    if t.complete and t.rx_complete_ms <= D:
        out = K.decode(data, (W, H))
        ss, when = P.ssim_rgb(img, out), f"complete at {t.rx_complete_ms:.0f} ms"
    else:
        out, ss, when = np.full_like(img, 128), 0.0, "not complete by D"
    return out, ss, when, t.wire_bytes_by(D) * 8 / (W * H)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--network", default="poor")
    ap.add_argument("--image", default="23")
    ap.add_argument("--run", type=int, default=1)
    ap.add_argument("--codec", choices=["j2k", "jpeg"], default="j2k",
                    help="j2k (default, the upgrade) adds a JPEG 2000 panel at the same budget; jpeg = original six panels")
    a = ap.parse_args()
    img = P.load_rgb(C.kodak_path(int(a.image)) if a.image.isdigit() else Path(a.image))
    s0_opt = json.load(open(C.OUT / "level1" / "summary.json"))["networks"][a.network]["s0"]
    D, B = float(s0_opt["t95_ms"]), float(s0_opt["wire_bpp"])
    ctx = S.context_of(a.network)
    sizes = S.image_sizes(img)
    print(f"network {a.network}: {ctx}; deadline D = {D:.0f} ms, bit budget B = {B:.3f} bpp (S0's own figures)")
    panels = [label(img, "original")]

    out, ss, when, bits, s0 = team(img, a.network, D, a.run)
    print(f"S0  team        q{s0['q']} r{s0['r']} {s0['receiver']}, stop-and-wait: {when}, {bits:.3f} wire bpp -> SSIM {ss:.4f}")
    panels.append(label(out, f"S0 team: SSIM {ss:.3f} ({when})"))

    rows = []
    for name, p in (("S2 same budget", S.choose_for_image(img, ctx, "deadline", deadline_ms=D, max_bpp=B, sizes=sizes)),
                    ("S2 same time", S.choose_for_image(img, ctx, "deadline", deadline_ms=D, sizes=sizes))):
        out, ss, when, bits = policy(img, a.network, p, D, a.run)
        print(f"{name:15s} q{p['q']} r{p['r']} {p['receiver']}, payload {p['payload']}, window {p['window']}, "
              f"{p['retries']} retries: {when}, {bits:.3f} wire bpp -> SSIM {ss:.4f}")
        panels.append(label(out, f"{name}: SSIM {ss:.3f} ({when})"))
        rows.append(p)

    Dt = D / 4
    out, ss, when, bits, _ = team(img, a.network, Dt, a.run)
    print(f"tight D/4 = {Dt:.0f} ms: S0 {when} -> SSIM {ss:.4f}")
    panels.append(label(out, f"S0 at D/4: SSIM {ss:.3f}"))
    out, ss, when, bits = policy(img, a.network, rows[0], Dt, a.run, progressive=True)
    print(f"tight D/4 = {Dt:.0f} ms: S2 progressive, {when}, {bits:.3f} wire bpp -> SSIM {ss:.4f}")
    panels.append(label(out, f"S2 progressive at D/4: SSIM {ss:.3f}"))

    if a.codec == "j2k":
        from smartqos_dl import j2k as K
        p = K.choose(img, ctx, "deadline", deadline_ms=D, max_bpp=B, codec="j2k")
        out, ss, when, bits = policy_j2k(img, a.network, p, D, a.run)
        print(f"S2 JPEG 2000     k{p['k']:g} r{p['r']}, payload {p['payload']}, window {p['window']}, "
              f"{p['retries']} retries: {when}, {bits:.3f} wire bpp -> SSIM {ss:.4f}")
        panels.insert(3, label(out, f"S2 JPEG 2000 same budget: SSIM {ss:.3f}"))
        panels.insert(4, label(img, "original"))

    out_path = C.OUT / "figures" / f"demo_e2e_{a.network}.png"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    c = len(panels) // 2
    Image.fromarray(np.concatenate([np.concatenate(panels[:c], 1), np.concatenate(panels[c:], 1)], 0)).save(out_path)
    print(f"saved {out_path}")


if __name__ == "__main__":
    main()
