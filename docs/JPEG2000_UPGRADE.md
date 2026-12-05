# Upgrade: JPEG 2000 as the sender's codec

JPEG 2000 compresses with a wavelet transform instead of 8 × 8 DCT blocks. At low bit rates it blurs instead of
showing blocks. On 30 test images, at the same bits per pixel, it scored 0.012–0.035 higher SSIM than our full JPEG
pipeline (resize + QRNet). This upgrade adds it to the system and tests it end to end in NS-3.

`make j2k` reruns the experiment, which takes about 12 minutes on 2 cores. Results are in `outputs/j2k/`, and the
figure is `outputs/figures/fig_j2k.png`.

## What was added

**Codec** (`smartqos_dl/j2k.py`):
- encoder and decoder through Pillow's OpenJPEG binding;
- irreversible 9/7 wavelet with the colour transform on (`mct=1`). Without the colour transform, which is
  OpenCV's default, JPEG 2000 does worse than JPEG;
- 11 compression ratios k (8 to 256) and 5 resize ratios r (1.0 to 0.25);
- the receiver decodes and upscales with a cubic filter. QRNet is not used, because it was trained on JPEG blocks.

**Quality cache:** SSIM, PSNR, file size and decode time for every (k, r), measured on the 50 optimisation
images. Test images are never used.

**Chooser:**
- `j2k.choose_for_image` uses the same rule, transfer tables and transport as the JPEG chooser;
- `j2k.choose_codec` takes, per image, whichever of the JPEG and JPEG 2000 choices promises the higher expected
  SSIM.

**Entry point:**

```python
from smartqos_dl import j2k, systems as S
p = j2k.choose(img, S.context_of("poor"), "deadline", deadline_ms=2150, max_bpp=0.32)                 # JPEG 2000 (default)
p = j2k.choose(img, S.context_of("poor"), "deadline", deadline_ms=2150, max_bpp=0.32, codec="jpeg")   # original path
data = j2k.encode(img, p["k"], p["r"]); out = j2k.decode(data, (img.shape[1], img.shape[0]))
```

`python scripts/demo_e2e.py --network poor` runs one Kodak image through NS-3. It now includes a JPEG 2000 panel
at S0's bit budget. On image 23 the result was SSIM 0.915 at 0.289 wire bpp, complete at 367 ms, against 0.897 at
0.311 bpp for JPEG.

**Delivery rule:** a JPEG 2000 file counts only if it arrives complete by the deadline. This version has no
partial decoding.

## Test

- 60 held-out test images × 4 NS-3 seeds on all 10 networks.
- Link told, so that only the codec differs.
- Selective-repeat transport throughout.

**Three regimes:**
- the per-image bit budget (S0's own bits) at S0's deadline D;
- bits free at D;
- the budget at D/2.

### Same bit budget as S0, at S0's deadline

| Network | JPEG (ours) | JPEG 2000 | Difference (95% interval) | Bits, JPEG 2000 ÷ JPEG |
|---|---|---|---|---|
| Good | 0.959 | 0.970 | +0.011 (+0.009 to +0.013) | 0.91 |
| Moderate | 0.859 | 0.864 | +0.005 (−0.000 to +0.011) | 0.89 |
| Poor | 0.728 | 0.742 | +0.015 (+0.009 to +0.022) | 1.00 |
| Congested | 0.751 | 0.760 | +0.009 (+0.003 to +0.016) | 0.91 |
| Unstable | 0.725 | 0.738 | +0.012 (+0.006 to +0.020) | 0.92 |
| Unseen A | 0.714 | 0.732 | +0.018 (+0.012 to +0.025) | 0.92 |
| Unseen B | 0.855 | 0.869 | +0.014 (+0.006 to +0.025) | 0.90 |
| Unseen C | 0.720 | 0.732 | +0.012 (−0.001 to +0.025) | 0.93 |
| Unseen D | 0.712 | 0.728 | +0.016 (+0.010 to +0.022) | 0.92 |
| Unseen E | 0.710 | 0.727 | +0.017 (+0.011 to +0.023) | 0.97 |

JPEG 2000 was better on all 10 networks, and on 8 the interval is above zero. It also used 0–11% fewer bits.

### Bits free and half the deadline

**Bits free:**
- On Unseen C and E, the two slowest links, JPEG 2000 gained +0.161 and +0.207 SSIM. With the same quality target
  its files are smaller, so 91–94% of images arrived in time instead of 72–75%.
- On Unseen B it lost 0.070 (88% shown instead of 95%).
- Elsewhere it gained between 0.000 and +0.031.

**Budget at half the deadline:**
- It gained +0.005 to +0.036 on 9 networks.
- On Congested it lost 0.021.

### The per-image switch

The switch that picks JPEG or JPEG 2000 per image (`choose_codec`) was worse than always using JPEG 2000. It still
beat JPEG on 9 of 10 networks under the budget, by +0.004 to +0.013. Its expected-SSIM estimates come from
averages over the optimisation images, and those averages favour QRNet's JPEG more than the test images bear out.

## Decision

- **JPEG 2000 becomes the recommended codec for the budgeted policy.** It beats JPEG at the same bits on every
  network.
- **JPEG stays the compatible option.** Any phone or browser opens it; Chrome and Firefox do not open JPEG 2000.
  It remains the choice when the receiver cannot be controlled, or when restart slices are needed for partial
  decoding.

## Limits

- The test told the sender the link. The measured-link version (probe) with JPEG 2000 has not been run yet.
- There is no partial or layered decoding yet. JPEG 2000 quality layers could give a progressive mode like the
  progressive JPEG.
- No receiver network has been trained for JPEG 2000. A QRNet trained on wavelet blur might add more.
- Encoding takes about 56 ms per image on a CPU, against about 1 ms for JPEG; decoding takes about 12 ms. Both are
  small next to the deadlines here.
