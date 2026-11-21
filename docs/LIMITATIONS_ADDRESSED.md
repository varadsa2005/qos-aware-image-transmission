# Limitations addressed (L1-L3)

Three limitations of the first version were fixed and measured again on the same 60 test images x 4 NS-3 seeds on
all ten networks, at the team system's (S0's) own deadline. Commands: `make limits`, `make metrics`.
Results: `outputs/limits/limits.json`, `outputs/limits/limits_systems.csv`, `outputs/metrics/metrics.json`.

## L1: the sender measures the link (`scripts/experiment_limits.py`)

- Probe per session: 32 packets of 500 bytes, 4 in flight. Rate from the 25th percentile of back-to-back arrival
  gaps, delay from the fastest one-way time, loss from missing packets shrunk toward 2% (weight 32 packets).
  The probe's 17.3 kB is charged to the session's 60 images.
- After every image: fastest one-way time, smoothed resend share, and a lower rate only after a missed deadline
  (x 0.8, floor 0.4 x probe rate), recovering toward the probe rate after on-time transfers.
- Result: SSIM within 0.000-0.014 of the told-link policy (mean 0.005); 99-100% shown by the deadline; +0.097 to
  +0.320 SSIM over S0 with every per-image interval above zero.
- Negative result kept: a first rule that averaged in each transfer's goodput collapsed the rate estimate (a small
  file's goodput is window-limited) and lost up to 0.137 SSIM (`limits_v1_passive_goodput.json`). The revised rule
  was written after seeing that, so its test numbers are not fully held out.

## L2: the bit budget holds per image

- Old budget: S0's mean spend on the optimisation images. S0 spends less on small images and stops when it gives up,
  so the policy used 0.97-1.61x S0's actual bits.
- New budget: S0's file size for this image x S0's wire-to-file ratio on the network (0.87-1.08), divided by the
  transfer table's worst under-prediction (1.024). Both calibrated on the optimisation images only.
- Result: 0.86-0.97x S0's bits on 9 of 10 networks (told link) and still +0.101 to +0.320 SSIM over S0. Unseen E
  (0.2 Mbps): 1.23x, because S0 shows only 56% of images there.

## L3: quality beyond SSIM (`scripts/experiment_metrics.py`, `smartqos_dl/perceptual.py`)

| Gain, 14 held-out Kodak images x 28 settings | SSIM | MS-SSIM | GMSD (lower better) | PSNR |
| --- | --- | --- | --- | --- |
| Hybrid vs plain decode | +0.0165, 14/14 | +0.0035, 14/14 | -0.0003, 5/14 (n.s.) | +0.13 dB, 14/14 |
| Hybrid vs classical DIP | +0.0082, 14/14 | +0.0015, 12/14 | +0.0020, 14/14 | -0.03 dB, 4/14 (n.s.) |
| Hybrid vs plain CNN | +0.0107, 14/14 | +0.0016, 14/14 | -0.0012, 3/14 (n.s.) | -0.08 dB, 3/14 (n.s.) |
| Classical DIP vs plain decode | +0.0083, 14/14 | +0.0020, 12/14 | -0.0024, 3/14 (n.s.) | +0.16 dB, 14/14 |

Positive = better for every measure. Spearman correlation with SSIM over all 1,568 cells: MS-SSIM 0.966, GMSD 0.947,
PSNR 0.925. LPIPS (AlexNet) is supported but needs torchvision's ImageNet weights, which need internet the first time.

## Still open

Real networks (everything is NS-3), a viewer study, available-bandwidth estimation under cross-traffic, and the bit
budget on the slowest link.
