"""Tests for the transmission upgrade: JPEG layouts, packets, Pareto tools, policy rules and the NS-3 program.
NS-3 tests are skipped when the built program is not found (set NS3_DIR)."""
import io
import sys
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from smartqos_dl import config as C, jpegslices as J, level2 as L2, pareto as PF, pipeline as P, statx as X, systems as S


@pytest.fixture(scope="module")
def img():
    rng = np.random.default_rng(0)
    base = np.linspace(0, 255, 160 * 224 * 3).reshape(160, 224, 3)
    return np.clip(base + rng.normal(0, 20, base.shape), 0, 255).astype(np.uint8)


def test_layouts_carry_the_same_image(img):
    data0, dec0 = P.transmit(img, 40, 1.0)
    assert J.encode(img, 40, 0) == data0                      # same encoder as the original pipeline
    for k in (1, 2):
        p = J.parse(J.encode(img, 40, k))
        assert J.assemble(p, np.ones(p.n, bool)) == p.data   # byte-exact reassembly
        rgb, lost = J.decode_partial(p, np.ones(p.n, bool))
        assert not lost.any() and (rgb == dec0).all()          # restart markers do not change the pixels
    pg = J.parse_progressive(J.encode(img, 40, progressive=True))
    assert pg.header + pg.slices[0] + b"\xff\xd9" == pg.data
    rgb, complete = J.decode_progressive(pg, len(pg.slices[0]))
    assert complete and (rgb == dec0).all()


def test_lost_slices_only_touch_their_rows(img):
    p = J.parse(J.encode(img, 40, 1))
    have = np.ones(p.n, bool)
    have[[1, 3]] = False
    rgb, lost = J.decode_partial(p, have)
    full = np.asarray(Image.open(io.BytesIO(p.data)).convert("RGB"))
    differ = np.where((rgb != full).any(axis=(1, 2)))[0]
    near = np.convolve(lost, np.ones(3), "same") > 0          # the decoder's chroma upsampling reaches one row out
    assert set(differ) <= set(np.where(near)[0])
    assert lost.sum() == 2 * 16 * 1
    keep = ~near
    assert (rgb[keep] == full[keep]).all()


@pytest.mark.parametrize("order", ["seq", "spread"])
def test_packets_round_trip(img, order):
    p = J.parse(J.encode(img, 60, 1))
    pk = J.packetise(p, 512, order)
    got = np.ones(len(pk.plan), bool)
    got[-1] = False
    hdr, have = J.receive(pk, got)
    units = J.parse_stream(pk.stream, pk.plan, got)
    assert hdr and units[J.HEADER_IDX] == p.header
    assert all(units[i] == p.slices[i] for i in np.where(have)[0])
    assert not have.all()


def test_progressive_prefix_is_usable(img):
    pg = J.parse_progressive(J.encode(img, 60, progressive=True))
    rgb0, c0 = J.decode_progressive(pg, 0)
    rgb_half, c1 = J.decode_progressive(pg, len(pg.slices[0]) // 2)
    assert not c0 and not c1 and rgb0.shape == img.shape
    assert P.ssim_rgb(img, rgb_half) >= P.ssim_rgb(img, rgb0) - 1e-6


def test_nondominated_and_hypervolume():
    rng = np.random.default_rng(1)
    F = rng.random((400, 3))
    nd = PF.nondominated3(F)
    brute = np.array([not ((F <= f).all(1) & (F < f).any(1)).any() for f in F])
    assert (nd == brute).all()
    norm = PF.Normaliser(F[nd])
    assert PF.hypervolume(F, norm) >= PF.hypervolume(F[:200], norm) - 1e-12


def test_team_controller_rules():
    assert S.s0_setting(dict(rate_mbps=10, delay_ms=10, loss=0.001))[("q")] == 90
    assert S.s0_setting(dict(rate_mbps=2, delay_ms=50, loss=0.02))["r"] == 0.75
    assert S.s0_setting(dict(rate_mbps=0.5, delay_ms=100, loss=0.05))["q"] == 45


def test_slow_link_guard():
    poor = S.context_of("poor")
    assert S.guarded_deadline(poor, "poor", 2000.0) == pytest.approx(2000.0)            # stored network: unchanged
    slower = dict(poor, rate_mbps=0.25)
    assert S.guarded_deadline(slower, "poor", 2000.0) == pytest.approx(1000.0)          # half the throughput
    faster = dict(poor, rate_mbps=5.0, delay_ms=10.0)
    assert S.guarded_deadline(faster, "poor", 2000.0) == pytest.approx(2000.0)          # never grows
    assert S.guarded_deadline(dict(poor, delay_ms=150.0), "poor", 2000.0) == pytest.approx(1900.0)
    assert S.guarded_deadline(slower, "poor", None) is None


def outputs_available():
    return (C.OUT / "tables" / "poor.npz").exists() and (C.OUT / "cache" / "image_cache_sandbox.npz").exists() \
        and (C.OUT / "policy" / "policy_table.json").exists()


@pytest.mark.skipif(not outputs_available(), reason="transfer tables, image cache or policy table missing")
def test_policy_choices(img):
    ctx = S.context_of("poor")
    a = S.choose_for_image(img, ctx, "deadline", deadline_ms=1500.0, max_bpp=0.5)
    b = S.choose_for_image(img, ctx, "deadline", deadline_ms=1500.0, max_bpp=0.5, guard=False)
    assert a == b and a["network"] == "poor"                         # the guard changes nothing on a stored network
    assert a["met"] and a["t95_ms"] <= 1500.0 and a["wire_bpp"] <= 0.5
    slow = dict(ctx, rate_mbps=0.2)
    c = S.choose_for_image(img, slow, "deadline", deadline_ms=1500.0)
    assert c["file_bytes"] <= S.choose_for_image(img, slow, "deadline", deadline_ms=1500.0, guard=False)["file_bytes"]
    fixed = S.best_fixed({"good": (2000.0, 3.0), "poor": (2500.0, 0.4)})
    assert fixed["requirements_met"] == 2


def test_level2_space():
    s = dict(q=50, r=0.75, layout="prog", order="spread", receiver="hybrid+", payload=1024, window=16, retries=1, m=2.0)
    k = L2.canonical(L2.to_index(s))
    back = L2.to_setting(k)
    assert back["order"] == "seq" and back["receiver"] == "hybrid"     # no slices, so no order and no SliceNet
    assert L2.SIZES.prod() > 6_000_000


def test_statistics():
    assert X.holm([0.01, 0.04, 0.03]) == pytest.approx([0.03, 0.06, 0.06])
    lo, hi = X.bootstrap_ci(np.ones(20))
    assert lo == hi == 1.0
    assert X.a12([2, 3], [1, 1]) == 1.0


# ------------------------------------------------------------------------------------------- NS-3
def ns3_available():
    try:
        from smartqos_dl import netsim as N
        N.binary()
        return True
    except Exception:
        return False


@pytest.mark.skipif(not ns3_available(), reason="NS-3 program qos-image-arq not built (set NS3_DIR)")
def test_legacy_mode_reproduces_the_team_pilot():
    from smartqos_dl import netsim as N
    orig = P.load_rgb(C.ROOT / "controlled_experiment.jpg")
    for sc, q, r, run, ms in (("good", 90, 1.0, 301, 793.23), ("moderate", 70, 0.75, 302, 1774.06), ("poor", 45, 0.5, 303, 2009.86)):
        data, _ = P.transmit(orig, q, r)
        t = N.transfer(data, sc, payload=1033, window=1, retries=1, legacy=True, timeout_ms=500, seed=35791, run=run)
        assert t.complete and t.received == data
        assert t.sender_ms == pytest.approx(ms, abs=0.01)


@pytest.mark.skipif(not ns3_available(), reason="NS-3 program qos-image-arq not built (set NS3_DIR)")
def test_selective_repeat_delivers_the_same_bytes(img):
    from smartqos_dl import netsim as N
    p = J.parse(J.encode(img, 60, 1))
    pk = J.packetise(p, 1024, "spread")
    t = N.transfer(pk.stream, "poor", payload=1024, window=16, retries=3, plan=pk.plan, seed=1, run=1)
    hdr, have = J.receive(pk, t.arrived_by(None))
    units = J.parse_stream(t.received, pk.plan, t.arrived_by(None))
    assert hdr and all(units[i] == p.slices[i] for i in np.where(have)[0])


@pytest.mark.skipif(not ns3_available(), reason="NS-3 program qos-image-arq not built (set NS3_DIR)")
def test_probe_measures_the_link():
    """L1: the paced probe recovers the bottleneck rate and delay of a plain link, and the policy then matches it."""
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
    import experiment_limits as EL
    from smartqos_dl import systems as S
    ctx, nbytes, _ = EL.probe("poor", run=1001)
    assert abs(ctx["rate_mbps"] - 0.5) < 0.05 and 100 <= ctx["delay_ms"] < 130 and nbytes > 0
    assert S.nearest(ctx) == "poor"


@pytest.mark.skipif(not ns3_available(), reason="NS-3 program qos-image-arq not built (set NS3_DIR)")
def test_tcp_mode_delivers_the_same_bytes(img):
    """TCP comparison: --transport=tcp carries the real file intact; a new connection pays its handshake
    (one round trip on a clean link) and an open one does not."""
    import subprocess
    import tempfile
    from smartqos_dl import netsim as N
    data = J.encode(img, 60)
    with tempfile.TemporaryDirectory() as td:
        src, dst, rep = Path(td) / "in.jpg", Path(td) / "out.jpg", Path(td) / "rep.txt"
        src.write_bytes(data)
        for warm, hs in ((0, 20.0), (1, 0.0)):
            out = subprocess.run([str(N.binary()), "--rateMbps=10", "--delayMs=10", "--loss=0", "--payload=1400",
                                  f"--input={src}", f"--output={dst}", f"--report={rep}"] + N.tcp_args(warm=bool(warm)),
                                 capture_output=True, text=True, check=True).stdout
            assert "Byte-for-byte identical: YES" in out
            r = N.read_tcp_report(rep)
            assert abs(r["connect_ms"] - hs) < 1.0 and not r["failed"]
            assert r["rx"][-1, 1] == len(data) and N.tcp_wire_by(r) > len(data)
