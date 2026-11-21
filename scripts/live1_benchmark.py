"""External reference: the standard grayscale JPEG artifact-removal protocol on LIVE1
(Y channel via MATLAB rgb2ycbcr, q in {10,20,30,40}, PSNR/SSIM on Y), plus a check of the
LIVE1 <-> Kodak overlap that motivated excluding LIVE1 from training.
QRNet is applied at r = 1 with its q input; DnCNN-3 is run through our torch-free loader to
verify it reproduces published numbers."""
import glob, json, sys, time
from pathlib import Path
import numpy as np, io
import jax, jax.numpy as jnp
from PIL import Image
from skimage.metrics import structural_similarity
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from smartqos_dl import config as C, nets, pipeline as P, train as T, torchfree  # noqa: E402

def matlab_y(rgb):
    x = rgb.astype(np.float64) / 255.0
    return np.clip(np.rint(16 + 65.481 * x[..., 0] + 128.553 * x[..., 1] + 24.966 * x[..., 2]), 0, 255).astype(np.uint8)

def thumb(a):
    g = np.asarray(Image.fromarray(a).convert("L").resize((48, 48), Image.BILINEAR), np.float64)
    g -= g.mean(); return g / (np.linalg.norm(g) + 1e-9)

def main():
    files = sorted(glob.glob(str(C.DATA / "live1" / "*")))
    kod = {i: thumb(P.load_rgb(C.kodak_path(i))) for i in range(1, 25)}
    overlap = []
    for f in files:
        t = thumb(P.load_rgb(f))
        best = max(kod, key=lambda i: float((t * kod[i]).sum()))
        overlap.append(dict(live1=Path(f).name, kodak=f"kodim{best:02d}", corr=float((t * kod[best]).sum())))
    hp, hcfg, _ = T.load(C.CKPT / "H_core.npz")
    qr = T._jitted(T._key(hcfg))
    import pandas as pd
    out = C.OUT / "results"; out.mkdir(parents=True, exist_ok=True)
    data, rows = {}, []
    for f in files:   # stage 1: JPEG + QRNet at all four qualities (fast)
        y = matlab_y(P.load_rgb(f))
        for q in (10, 20, 30, 40):
            buf = io.BytesIO(); Image.fromarray(y).save(buf, format="JPEG", quality=q)
            d01 = np.asarray(Image.open(io.BytesIO(buf.getvalue())).convert("L")).astype(np.float32) / 255.0
            data[(f, q)] = (y, d01)
            t0 = time.perf_counter(); o = np.asarray(qr(hp, d01[..., None], float(q), 1.0, 1.0, 1.0))[..., 0]
            t = time.perf_counter() - t0
            for m, oo, tt in (("jpeg", d01, 0.0), ("qrnet", o, t)):
                rows.append(score(f, q, m, y, oo, tt))
    pd.DataFrame(rows).to_csv(out / "live1_benchmark.csv", index=False)
    json.dump(sorted(overlap, key=lambda r: -r["corr"]), open(out / "live1_overlap.json", "w"), indent=1)
    print(pd.DataFrame(rows).groupby(["method", "q"])[["psnr", "ssim", "sec"]].mean().round(4).to_string(), flush=True)
    print("STAGE1", sorted(overlap, key=lambda r: -r["corr"])[:16], flush=True)
    # stage 2: DnCNN-3 reproduction at q = 10, 20 (published references exist), padded to 128-multiples
    dn = nets.dncnn_params_from_state_dict(torchfree.load(C.PRETRAINED / "dncnn3.pth"))
    dnj = jax.jit(nets.dncnn_apply)
    for f in files:
        for q in (10, 20):
            y, d01 = data[(f, q)]; H, W = d01.shape
            pad = np.pad(d01, ((0, (-H) % 128), (0, (-W) % 128)), mode="reflect")
            t0 = time.perf_counter(); o = np.asarray(dnj(dn, jnp.asarray(pad[None, ..., None])))[0, :H, :W, 0]
            rows.append(score(f, q, "dncnn3", y, o, time.perf_counter() - t0))
        print("dn", Path(f).name, flush=True)
    df = pd.DataFrame(rows); df.to_csv(out / "live1_benchmark.csv", index=False)
    print(df.groupby(["method", "q"])[["psnr", "ssim", "sec"]].mean().round(4).to_string())


def score(f, q, m, y, o, t):
    o8 = np.clip(np.rint(o * 255), 0, 255).astype(np.uint8)
    return dict(image=Path(f).name, q=q, method=m, psnr=P.psnr(y, o8), sec=t,
                ssim=structural_similarity(y, o8, data_range=255, gaussian_weights=True, sigma=1.5,
                                           use_sample_covariance=False))


if __name__ == "__main__":
    main()
