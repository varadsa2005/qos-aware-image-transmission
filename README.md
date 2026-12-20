# Smart QoS: QoS-aware image transmission

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25448189.svg)](https://doi.org/10.5281/zenodo.25448189)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

Send a photo over a bad network and get the best picture you can by a deadline. The sender chooses the JPEG
quality *q*, the resize ratio *r*, how the file is cut into packets and how it is retransmitted; the receiver
repairs what arrived and enhances it. Every choice is scored end to end: the image is sent through an NS-3
simulation of the link, decoded, repaired and compared with the original (SSIM, PSNR), together with the time
it took and the bits it used.

This repository holds the team's original work (NS-3 networking experiments, the adaptive pilot and the
receiver-side enhancement study) and the full upgrade described in the research plan. Measured results, with
the files they come from, are in **[RESULTS.md](RESULTS.md)**.

---

## What the system does

```
 image ──► SENDER ───────────────────────► NS-3 LINK ─────────────────► RECEIVER ──────────────────► score
           q, r (resize + JPEG)             rate, delay, loss,           decode what arrived by D      SSIM, PSNR
           layout: baseline | progressive   bursts, cross-traffic,       (whole file, progressive      vs original,
                   | restart slices k=1,2,4 rate switches                prefix or surviving slices)   time, bits
           packets: payload, slice order    selective-repeat ARQ:        repair: SliceNet / linear
                                            window w, retries t, RTO      enhance: none | classical |
                                                                          hybrid (DIP + CNN)
                ▲
                │ setting for this link, this image and this deadline
           POLICY (run time): nearest stored network ─► exact front ─► content-aware pick ─► slow-link guard
                ▲
           OPTIMISER (offline): Level 1 exact enumeration (99,144 settings per network, < 1 s)
                                Level 2 constrained Bayesian optimisation (qLogNEHVI) for partial delivery
```

### What is new compared with the team's version

| Part | Team version (kept, still runs) | This version |
|---|---|---|
| Decision | three hand-set thresholds on bandwidth, delay and loss (q90/r1.0, q70/r0.75, q45/r0.5) | per-network exact Pareto fronts over q, r, receiver and transport; a run-time policy that also looks at the image itself (content-aware) and guards against links slower than any it was built for |
| Transport | stop-and-wait, one retry, fixed 500 ms timeout (`scratch/qos-image-transfer-real.cc`) | `scratch/qos-image-arq.cc`: selective repeat with window *w*, adaptive RTO (RFC 6298 + Karn), retry limit *t*, critical-packet retries, packet plans, receiver reports; `--legacy=1` reproduces the team's transfer to 0.01 ms |
| Networks | Good, Moderate, Poor (fixed rate, delay, packet loss) | plus Congested (on-off UDP cross-traffic, per-bit loss), Unstable (rate switches, Gilbert–Elliott bursts) and five held-out networks never used for optimisation |
| JPEG | one baseline file; lose a packet, lose the image | baseline, progressive, or restart-marker slices that decode independently; the receiver shows whatever arrived by the deadline |
| Receiver | hybrid enhancement of a complete file | SliceNet, a loss-aware CNN that repairs lost slices (C1), before the hybrid enhancer |
| Optimisation | NSGA-II with 8 evaluations | exact enumeration where the problem separates (Level 1), constrained Bayesian optimisation warm-started from the exact front where it does not (Level 2), NSGA-II kept as a baseline |
| Evaluation | one image, one run per network | 506 held-out test images, NS-3 seeds, paired bootstrap intervals, Wilcoxon and Holm tests, held-out networks, oracle regret |

### Contributions (research plan, Section 7)

- **C1 Loss-aware repair for standard JPEG.** Restart-marker slices make each packet group decodable on its own;
  SliceNet, conditioned on the loss mask and q, fills the lost rows before the hybrid enhancer. Any JPEG decoder
  can still open the file.
- **C2 Joint design under partial delivery.** With a decode deadline, q, r, layout, slice order, receiver, payload,
  window, retries and deadline are chosen together and scored on the received image.
- **C3 Exact decomposition with Bayesian refinement.** The separable part (complete-or-fail delivery) is solved
  exactly from an image cache and NS-3 transfer tables; the coupled part is searched by constrained qLogNEHVI,
  warm-started from the exact front.
- **C4 Context-conditioned operating policy.** Stored fronts are chosen at run time from the measured link,
  per image, with a guard for links worse than any stored one.
- **C5 Reproducible simulated QoS.** Explicit queue disciplines, the stop-and-wait latency floor, validated
  transfer tables and fixed seeds.

Each contribution has a hypothesis (H1–H7) that could fail; RESULTS.md reports which held and which did not.
No claim is made against systems that were not re-run here.

## Results at a glance

In short: at the team system's own deadline and bit budget, the proposed system showed an image for 99–100% of test transfers (team system: 55–86%) with 0.12–0.34 higher mean SSIM on all ten networks; selective repeat is 4–26 times faster than stop-and-wait; exact optimisation replaces search where the problem separates, and warm-started Bayesian optimisation beat NSGA-II in every run where it does not. The negatives are reported too: the policy spends a few percent more bits than the team system actually spent, the loss-aware repair gain is small (+0.0016 SSIM), and joint design helps only under tight deadlines on changing links.

<!-- results:start (written by scripts/report.py from the result files; do not edit by hand) -->
| hypothesis | measured | verdict | evidence |
|---|---|---|---|
| H1 loss-aware repair beats concealment + hybrid at 5–20% loss (C1) | +0.0016 SSIM over all cases, test split (interval [+0.0015, +0.0018]) | holds (small effect) | outputs/repair/repair_test.json |
| H2 joint beats layered under partial delivery, Moderate (C2) | layered loses 2.8% of HV (CI 1.4%–3.0%); best SSIM within 0.5–4 s differs by at most 0.041 | holds | outputs/level2/moderate/summary.json |
| H2 joint beats layered under partial delivery, Poor (C2) | layered loses 0.3% of HV (CI 0.3%–0.7%); best SSIM within 0.5–4 s differs by at most 0.000 | holds formally, negligible in size | outputs/level2/poor/summary.json |
| H2 joint beats layered under partial delivery, Unstable (C2) | layered loses 2.7% of HV (CI 1.1%–3.1%); best SSIM within 0.5–4 s differs by at most 0.143 | holds | outputs/level2/unstable/summary.json |
| H3 warm qLogNEHVI reaches NSGA-II's final HV in a third of the evaluations, Moderate (C3) | reached at 20 of 80; final HV 0.972 vs NSGA-II 0.955 | holds | outputs/level2/moderate/summary.json |
| H3 warm qLogNEHVI reaches NSGA-II's final HV in a third of the evaluations, Poor (C3) | reached at 20 of 80; final HV 0.971 vs NSGA-II 0.945 | holds | outputs/level2/poor/summary.json |
| H3 warm qLogNEHVI reaches NSGA-II's final HV in a third of the evaluations, Unstable (C3) | reached at 20 of 80; final HV 0.975 vs NSGA-II 0.935 | holds | outputs/level2/unstable/summary.json |
| H4a policy dominates S0 at S0's deadline and bits on the optimisation networks (C4) | SSIM +0.117 to +0.339, all intervals above 0; bits +1% to +14% vs S0 | partly (better and on time, not fewer bits) | outputs/e2e/e2e.json |
| H4b on held-out networks, policy regret below the best fixed setting's (C4) | mean regret -0.055 vs -0.033; lower on 3 of 5 | holds | outputs/e2e/e2e.json |
| H5 SSIM and PSNR rank settings alike (Spearman at least 0.9) | rho = 0.998 | holds | outputs/cache/image_cache_sandbox.npz |
| H6 selective repeat at least halves t95 on Moderate and Poor (C5) | 4.0x at least | holds | outputs/transport/transport.json |
| H7 policy points generalise to test images (gap at most 0.01 SSIM) | largest gap 0.0055 | holds | outputs/e2e/e2e.json |
<!-- results:end -->

Full tables, figures and the cost of every experiment: [RESULTS.md](RESULTS.md).

**Upgrade: JPEG 2000** (`make j2k`, [docs/JPEG2000_UPGRADE.md](docs/JPEG2000_UPGRADE.md)).
- At the same per-image bit budget, sending JPEG 2000 instead of JPEG raised mean SSIM on all 10 networks:
  +0.005 to +0.018, with the interval above zero on 8. It also used 0-11% fewer bits. At half the deadline it lost 0.021 on Congested.
- With bits free, the gain is +0.16 and +0.21 SSIM on the two slowest links, because more images arrive in time.
  On Unseen B it lost 0.07.
- The sender's entry point is `j2k.choose(img, context, ..., codec="j2k")`. JPEG 2000 is the default, `codec="jpeg"` keeps the
  original JPEG + QRNet path for receivers that cannot open JPEG 2000, and `codec="auto"` picks per image (measured weaker than always JPEG 2000).
- `python scripts/demo_e2e.py --network poor` now adds a JPEG 2000 panel at S0's budget (`--codec jpeg` for the original six panels).

**UDP or TCP?** (`make tcp`, [docs/TCP_COMPARISON.md](docs/TCP_COMPARISON.md)).
- Both transports deliver 99-100% of files. The difference is time.
- Against stop-and-wait, 8 of 10 TCP configurations were faster in 39 of 40 cells (the other two in 33-34). Most of the gain over the team
  system therefore comes from leaving stop-and-wait, and TCP gives that too.
- Standard TCP (Cubic, new connection, 1 s minimum timeout) takes 1.8x as long as selective repeat to the 95th
  percentile. End to end, with the same chooser and budget, it loses 0.15-0.25 SSIM on Unstable and on Unseen A, C
  and E.
- The best TCP (BBR, 200 ms minimum timeout, open connection) is close to selective repeat at the team's deadline:
  UDP is ahead by 0.000-0.021 on 8 networks. At half that deadline UDP is ahead by up to 0.195 SSIM on 7 networks.
- At equal bits and a generous deadline, the team's hand-set settings over TCP are about as good as the optimiser.

---

## Quick start on a Mac

You need macOS with the Xcode command-line tools (`xcode-select --install`), Homebrew and
[uv](https://docs.astral.sh/uv/). Everything runs on the CPU.

```bash
# 1. Python environment (from the project folder)
uv venv --python 3.12 .venv
source .venv/bin/activate
uv pip install -r requirements.txt
uv pip install -r requirements-bo.txt        # optional: only for the Level-2 Bayesian study

# 2. NS-3 3.49 with the project's transfer program (about 10 minutes, once)
brew install cmake ninja
mkdir -p ~/Documents/ns3-work && cd ~/Documents/ns3-work
git clone --depth 1 --branch ns-3.49 https://gitlab.com/nsnam/ns-3-dev.git ns-3-dev
cd ns-3-dev
./ns3 configure --build-profile=optimized --disable-examples --disable-tests --disable-python \
    --enable-modules=core,network,internet,point-to-point,applications,traffic-control,flow-monitor
./ns3 build
cd -                                          # back to the project folder
export NS3_DIR=~/Documents/ns3-work/ns-3-dev   # add this line to ~/.zshrc
make ns3                                      # copies scratch/qos-image-arq.cc into NS-3 and builds it

# 3. Images (about 250 MB, every file SHA-256 checked)
python scripts/get_data.py                    # Kodak, CBSD68, McMaster, Set14, validation set, DnCNN-3 weights
python scripts/get_more_data.py               # BSDS500, COCO128, Urban100
python scripts/prepare_data.py                # removes near-duplicates and draws the splits

# 4. Check and run
make check                                    # says exactly what is missing, if anything
make quick                                    # tests + NS-3 demo + RESULTS.md (a few minutes)
```

If NS-3 is not where `NS3_DIR` points, `make check` says so. The GitHub mirror
`https://github.com/nsnam/ns-3-dev-git` works as well as GitLab.

### The demo for a presentation

```bash
python scripts/demo_e2e.py --network poor                 # Kodak image 23, NS-3 run 1
python scripts/demo_e2e.py --network moderate --image 5
python scripts/demo_e2e.py --network unstable --image path/to/photo.png
```

One image is sent through NS-3 four ways: the team's system (S0), the proposed policy at S0's own deadline and bit
budget, the proposed policy at S0's deadline with bits free, and both at a quarter of the deadline (where S0 shows
nothing and the progressive JPEG still shows a picture). It prints time, bits and SSIM for each and saves
`outputs/figures/demo_e2e_<network>.png`.

### Using the policy from your own code

```python
from smartqos_dl import systems as S
from smartqos_dl import pipeline as P

img = P.load_rgb("photo.png")
context = dict(rate_mbps=0.8, delay_ms=120.0, loss=0.02)         # measured or configured link
pick = S.choose_for_image(img, context, mode="deadline", deadline_ms=1500.0, max_bpp=0.5)
print(pick)   # q, r, receiver, payload, window, retries, predicted SSIM, t95, bits, matched network
```

---

## Reproducing every result

All results ship in `outputs/`, so `make report` rebuilds RESULTS.md and the figures without rerunning anything.
To rerun from scratch (`make reproduce`, in this order):

| Step | Command | What it does | Time on 2 cores |
|---|---|---|---:|
| transfer tables | `make tables` | 46,656 NS-3 transfers per network (18 sizes, 3 payloads, 9 windows, 4 retry limits, 24 seeds) | 36 min |
| image cache | `make image-cache` | SSIM, PSNR, CPU time for 50 optimisation images at 306 (q, r) and 3 receivers | 47 min |
| Level 1 | `make level1` | exact fronts for every network, S0 through NS-3, NSGA-II reference runs, policy table | 3 min |
| table check | `make validate` | tables against direct NS-3 runs at new file sizes | 3 min |
| transport | `make transport` | H6: selective repeat against stop-and-wait, queue disciplines | a few minutes |
| SliceNet | `make slicenet` | trains the loss-aware repair network and its mask-free control | 41 min (1 core) |
| repair | `make repair` | H1 on the validation (128 images) and test (506 images) splits | 62 min (1 core) |
| end to end | `make e2e` | H4 and H7: 60 test images x 4 seeds x 10 networks, then all 506 test images | 15 min |
| Level 2 | `make level2` | H2 and H3 on Poor, Unstable and Moderate: five optimisers x 3 runs x 80 NS-3-scored settings each | 4–5 h |
| limitations | `make limits` | L1, L2: measured link (probe + passive updates) and per-image bit budget, same 60 images x 4 seeds x 10 networks | 10 min |
| quality measures | `make metrics` | L3: receiver study re-scored with MS-SSIM and GMSD (and LPIPS if installed) | 10 min |
| UDP or TCP | `make tcp` | selective repeat vs 10 TCP configurations: transport (4 sizes x 10 networks x 100 runs), end to end (60 images x 4 seeds x 10 networks), equal-bits and half-deadline checks | 15 min |
| PNG or JPEG | `make png` | PNG and WebP-lossless against JPEG, and a switch that sends lossless when it fits the deadline (60 images x 4 seeds x 10 networks, at D and D/2) | 3 min |
| JPEG 2000 upgrade | `make j2k` | JPEG 2000 as a second codec, chosen with the same rule, tables and transport: budget, bits free and half deadline (60 images x 4 seeds x 10 networks) | 12 min |
| report | `make report` | RESULTS.md and `outputs/figures/fig_*.png` | 1 min |

Times are for a 2-vCPU cloud machine; an 8-core laptop is about 3 times faster. Every script prints what it
writes. Seeds are fixed (master seed 42), so a rerun reproduces the numbers up to floating-point noise.

The receiver-side study from before the upgrade (enhancer training, tuning, NSGA-II/PSO over q and r) is still
reproduced by `make all`.

---

## Project layout

```
scratch/qos-image-arq.cc        NS-3 program: selective-repeat ARQ, loss models, cross-traffic, legacy mode, TCP mode
scratch/qos-*.cc                the team's NS-3 programs (unchanged)
configs/networks.json           the 10 networks (5 for optimisation, 5 held out)
configs/datasets_*.json         image sets and splits; more_data_manifest.json holds their checksums
smartqos_dl/
  netsim.py                     runs the NS-3 program (single transfers, batched sweeps, link probe, TCP mode)
  tables.py                     transfer tables: completion probability, tail time, wire bytes at any file size
  jpegslices.py                 baseline / progressive / restart-slice JPEG, packet plans, partial decoding
  conceal.py, slicenet.py       linear concealment and the loss-aware repair network (JAX)
  enhance.py, classical.py, nets.py   receiver enhancement: classical DIP, CNN, hybrid (team's receiver study)
  level1.py, pareto.py          exact enumeration, Pareto fronts, hypervolume, policy table
  level2.py, level2_opt.py      the coupled problem, its NS-3 evaluator and the optimisers (BoTorch, NSGA-II, Sobol)
  systems.py                    the team controller S0, the policy, content-aware choice, slow-link guard
  statx.py                      bootstrap intervals, Wilcoxon, Holm, Vargha–Delaney A12
scripts/                        one script per experiment (see the table above); demo_e2e.py; report.py
tests/                          pytest: JPEG layouts, packets, Pareto tools, policy rules, NS-3 legacy reproduction
outputs/                        every result file, the trained networks and the figures
docs/TEAM_NETWORK_README.md     the team's networking README (NS-3 scenarios, Wi-Fi runs, adaptive pilot)
docs/PRESENTATION_NOTES.md      talking points, what to show, likely questions with honest answers
docs/LIMITATIONS_ADDRESSED.md   the three limitation fixes (measured link, per-image budget, more quality measures)
docs/TCP_COMPARISON.md          UDP selective repeat against 10 TCP configurations, transport and end to end
audit/                          the pre-implementation research audit (optimiser comparison, feasibility)
```

The team's scripts (`scripts/run_adaptive_end_to_end.py`, `ns3_bridge.py`, `results/`) are unchanged and still run.

---

## How it works, briefly

**Transport.** The new NS-3 program sends the file in numbered packets over a point-to-point link with a
selective-repeat window. Retransmission timeouts follow RFC 6298 with Karn's rule, plus a floor of 1.5 × SRTT so
that queueing on slow links does not trigger spurious retransmissions. Packets that carry JPEG headers get extra
retries. The receiver writes a report of when each packet arrived, so a deadline can be applied afterwards to the
same run.

**Level 1 (complete-or-fail).** If the receiver waits for the whole file, image quality and transfer behaviour
separate: SSIM depends on (q, r, receiver), and the transfer depends only on the file size and the transport
setting. The image cache stores the first per image; the NS-3 tables store the second at 18 file sizes and are
interpolated at each image's own size. All 99,144 settings are then scored exactly and the Pareto front
(expected SSIM, 95th-percentile time, wire bits) is read off in under a second per network.

**Level 2 (partial delivery).** With a deadline the receiver shows what has arrived, so quality depends on which
packets were late: every setting has to be sent through NS-3 and decoded. The space has 6.6 million settings and
an evaluation takes seconds, so the search is constrained qLogNEHVI on a mixed-variable Gaussian process,
warm-started from the Level-1 front, with NSGA-II and Sobol sampling as baselines on the same evaluator.

**Policy.** At run time the sender matches the measured link (rate, delay, loss) to the nearest stored network and
picks from its front: best quality within a deadline and bit budget, cheapest within a quality target, or a
balanced point. The content-aware variant encodes the image at every (q, r) first (about 0.6 s) and looks its own
file sizes up in the table. When the link is slower than its match, the slow-link guard shrinks the planning
deadline by the throughput ratio and the extra round trip; it never loosens it.

---

## Limitations

- Every network is simulated; nothing was measured on a real link. The sender now measures the link itself (a paced
  probe plus updates from every transfer, `make limits`), losing at most 0.014 SSIM against being told it; the probe
  sees bottleneck capacity, not the share cross-traffic leaves.
- Level-1 tail times are interpolated from 24 seeds per table cell; on the variable networks the interpolation error
  of the 95th percentile is large (RESULTS.md, Section 8). End-to-end figures are measured directly in NS-3.
- Quality is measured by SSIM, PSNR, MS-SSIM and GMSD (`make metrics`; LPIPS too where its weights can be downloaded).
  The hybrid's gain holds under MS-SSIM but not under GMSD; no viewer study was run.
- With a per-image bit budget the policy uses 0.86-0.97x the team system's wire bits on 9 of 10 networks, but not on
  Unseen E (0.2 Mbps), where meeting them would mean missing the deadline.
- The Level-2 optimiser comparison uses 3 runs per optimiser (one run takes from half a minute to 14 minutes of NS-3 and decoding), so it
  rests on effect sizes (every warm-started run beat every other run) rather than significance tests.
- SliceNet's gain over linear concealment is consistent but small (+0.0016 SSIM on the test images); most of the
  benefit of the loss-tolerant layout comes from restart markers and concealment themselves.
- Comparisons are against the team's own system, fixed settings and per-network oracles on the same simulator,
  images and seeds.
- The UDP selective repeat has no congestion control: its window is fixed per network by the optimiser, so unlike
  TCP it is not fair to competing flows. ns-3's TCP lacks Linux's RACK and Tail Loss Probe, so real TCP may be
  somewhat faster than measured; QUIC was not tested ([docs/TCP_COMPARISON.md](docs/TCP_COMPARISON.md)).

Details of the three fixes: [docs/LIMITATIONS_ADDRESSED.md](docs/LIMITATIONS_ADDRESSED.md).

The team's original networking documentation is in [docs/TEAM_NETWORK_README.md](docs/TEAM_NETWORK_README.md).


## Citation and Archival Record

SmartQoS is archived on Zenodo with a permanent DOI.

- **Project:** SmartQoS: QoS-Aware Image Transmission
- **Version:** 1.0.0
- **Release date:** December 20, 2026
- **Version DOI:** [10.5281/zenodo.25448190](https://doi.org/10.5281/zenodo.25448190)
- **Concept DOI:** [10.5281/zenodo.25448189](https://doi.org/10.5281/zenodo.25448189)
- **License:** MIT

### Authors

1. Varad Sanjay Arsude
2. Akshat Agrawal
3. Naveen Mittal
4. Aditya Raj

### How to Cite

If you use this software in your research, please cite the archived version:

Arsude, V. S., Agrawal, A., Mittal, N., & Raj, A. (2026). *SmartQoS: QoS-Aware Image Transmission* (Version 1.0.0). Zenodo. https://doi.org/10.5281/zenodo.25448190

The `CITATION.cff` file is also provided in the repository for machine-readable citation metadata.