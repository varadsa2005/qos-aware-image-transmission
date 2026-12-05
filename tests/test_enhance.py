"""Unit tests (plan Day 9): run with `python -m pytest -q tests` or `python tests/test_enhance.py`."""
import inspect
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from smartqos_dl import config as C, data as Dt, enhance as E, nets, pipeline as P, train as T  # noqa: E402


def _case(q=30, r=0.5, i=None):
    img = P.load_rgb(C.kodak_path(i or C.KODAK_OPT[0]))
    data, dec = P.transmit(img, q, r)
    return img, data, dec


def test_ssim_matches_skimage():
    from skimage.metrics import structural_similarity
    img, _, dec = _case()
    out = P.restore_baseline(dec, (img.shape[1], img.shape[0]))
    ref = structural_similarity(img, out, channel_axis=2, data_range=255)
    assert abs(P.ssim_rgb(img, out) - ref) < 1e-10
    assert abs(P.ssim_rgb_fast(img, out) - ref) < 1e-6


def test_evaluate_matches_pipeline():
    img = P.load_rgb(C.kodak_path(C.KODAK_OPT[0]))
    m = P.evaluate(img, 30, 0.5)
    _, dec = P.transmit(img, 30, 0.5)
    assert abs(m["ssim"] - P.ssim_rgb(img, P.restore_baseline(dec, (img.shape[1], img.shape[0])))) < 1e-12


def test_quality_estimate_within_2():
    img = P.load_rgb(C.kodak_path(C.KODAK_OPT[0]))
    for q in range(10, 96, 5):
        assert abs(P.estimate_quality(P.transmit(img, q, 0.75)[0]) - q) <= 2


def test_zero_init_is_baseline():
    img, _, dec = _case()
    W, H = img.shape[1], img.shape[0]
    cfg = dict(mode="y", cond=True, grid=True, s=1, D=4, C=16)
    out = P.to_uint8(P.ycc2rgb(T.restore_ycc(nets.init_qrnet(cfg), cfg, dec, 30, 0.5, (W, H))))
    assert np.abs(out.astype(int) - P.restore_baseline(dec, (W, H))).max() <= 1


def test_batch_maps_match_inference_maps():
    meta = np.array([[30, 0.5, 8, 12, 0.5, 0.5], [75, 1.0, 0, 4, 1.0, 1.0]], np.float32)
    for mode in ("y", "ycc"):
        cfg = dict(mode=mode, cond=True, grid=True)
        a = Dt.batch_maps(meta, 64, cfg)
        b = np.stack([nets.cond_maps(64, 64, m[0], m[1], m[4], m[5], m[2], m[3], cfg) for m in meta])
        assert np.abs(a - b).max() < 1e-6


def test_enhance_shape_dtype_determinism_and_no_original():
    assert "orig" not in " ".join(inspect.signature(E.enhance).parameters)  # never sees the original
    img, _, dec = _case(15, 0.5)
    W, H = img.shape[1], img.shape[0]
    for m in ["none", "classical", "hybrid"]:
        try:
            a = E.enhance(dec[..., ::-1].copy(), 15, 0.5, out_size=(W, H), method=m)
        except FileNotFoundError:
            continue  # model/params not trained yet
        b = E.enhance(dec[..., ::-1].copy(), 15, 0.5, out_size=(W, H), method=m)
        assert a.shape == (H, W, 3) and a.dtype == np.uint8
        assert np.array_equal(a, b)


if __name__ == "__main__":
    for name, f in list(globals().items()):
        if name.startswith("test_"):
            f(); print("ok", name)


def test_perceptual_measures():
    from smartqos_dl import perceptual as Q
    img, _, dec = _case(q=15)
    out = P.restore_baseline(dec, (img.shape[1], img.shape[0]))
    assert abs(Q.ms_ssim(img, img) - 1.0) < 1e-9 and Q.gmsd(img, img) < 1e-9
    assert 0.5 < Q.ms_ssim(img, out) < 1.0 and Q.gmsd(img, out) > 0.01


def test_jpeg2000_codec():
    """JPEG 2000 path: sizes fall as the compression ratio grows, the decode is full size, and at the same bits it
    beats plain JPEG on this image (the reason it was added; colour transform on)."""
    from smartqos_dl import j2k as K
    img = P.load_rgb(C.kodak_path(C.KODAK_OPT[0]))
    sz = K.image_sizes(img)
    assert sz.shape == (len(K.KG), len(K.RG)) and (np.diff(sz[:, 0]) < 0).all()
    ss, _, nb, _ = K.score(img, 32, 1.0)
    out = K.decode(K.encode(img, 32, 1.0), (img.shape[1], img.shape[0]))
    assert out.shape == img.shape and 0.5 < ss < 1.0
    bpp = nb * 8 / (img.shape[0] * img.shape[1])
    best_jpeg = max(P.ssim_rgb(img, P.upscale(P.transmit(img, q, 1.0)[1], (img.shape[1], img.shape[0])))
                    for q in range(5, 100, 5) if len(P.transmit(img, q, 1.0)[0]) * 8 / (img.shape[0] * img.shape[1]) <= bpp)
    assert ss > best_jpeg


def test_codec_entry_point():
    """The upgrade's sender entry point: JPEG 2000 by default, JPEG on request, a bad name refused."""
    import pytest
    from smartqos_dl import j2k as K, systems as S
    if not (C.OUT / "level1" / "summary.json").exists():
        pytest.skip("needs the transfer tables (make level1)")
    img = P.load_rgb(C.kodak_path(C.KODAK_OPT[0]))
    ctx = S.context_of("poor")
    assert K.DEFAULT_CODEC == "j2k" and K.choose(img, ctx, deadline_ms=2150)["codec"] == "j2k"
    assert K.choose(img, ctx, deadline_ms=2150, codec="jpeg")["codec"] == "jpeg"
    assert K.choose(img, ctx, deadline_ms=2150, codec="auto")["codec"] in ("jpeg", "j2k")
    with pytest.raises(ValueError):
        K.choose(img, ctx, codec="png")
