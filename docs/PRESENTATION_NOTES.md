# Presentation notes

Talking points for presenting the upgraded system. Every number here is in RESULTS.md with the file it comes from;
re-check after rerunning anything.

## The one-line pitch

Instead of three hand-set rules, the sender picks JPEG quality, resize, packet layout and retransmission settings
from exact, measured trade-off curves for the link it is on and for the image it is sending, and the receiver
repairs what was lost, so the picture arrives on time far more often and looks better when it does.

## What to show live

```bash
python scripts/demo_e2e.py --network poor        # Kodak 23 through NS-3: team system vs proposed, 4 panels + printout
```

Then open, in this order:

1. `outputs/figures/demo_e2e_poor.png`: same image, same network. The team system (S0) arrives late at a quarter of
   the deadline and shows nothing; the progressive JPEG chosen by the policy still shows a full picture.
2. `outputs/figures/fig_transport.png`: stop-and-wait against selective repeat. 4–26x faster on Moderate, 5.6–14x on
   Poor, at equal delivery.
3. `outputs/figures/fig_level1_fronts.png`: the exact trade-off curve per network, the team's operating point (orange
   diamond) and the best point at the team's own time and bits (blue dot).
4. `outputs/figures/fig_e2e.png`: 60 held-out images on 10 networks, 5 of them never used for optimisation.

## The story (about six slides)

1. **Problem.** An image must arrive by a deadline over a lossy, slow link. Quality, time and bits pull against each
   other, and the right balance depends on the link and on the image.
2. **Baseline (team system, S0).** Three threshold rules choose q and r; stop-and-wait with one retry; the receiver
   waits for the whole file. It works, but it cannot adapt to the image or recover a late file.
3. **What we built.** A selective-repeat transport in NS-3 (the team's transfer is still reproduced exactly in
   legacy mode); JPEG layouts that survive loss (progressive, restart slices); a loss-aware repair network; exact
   optimisation of 99,144 settings per network in under a second; Bayesian optimisation for the deadline problem;
   a run-time policy that is content-aware and guarded for slower links.
4. **Results.** At S0's own deadline the policy showed an image for 99–100% of test transfers against 55–86% for S0,
   and mean SSIM was 0.12–0.34 higher on every network (all per-image 95% intervals above zero). Exact enumeration
   beats NSGA-II at the team's budget (NSGA-II with 8 evaluations keeps 55–75% of the front's hypervolume).
   For the deadline problem, Bayesian optimisation warm-started from the exact front beat NSGA-II, a better NSGA-II
   and random sampling in every run on all three networks (final hypervolume share 0.971–0.975 against NSGA-II's
   0.935–0.955). Joint design pays under tight deadlines on changing links: within 500 ms, a restart-sliced JPEG decoded
   at the deadline gives +0.143 SSIM on Unstable and +0.041 on Moderate over the best layered design. Generalisation
   from 50 optimisation images to 506 test images: largest gap 0.0055 SSIM.
5. **What did not work, honestly.** The policy spends 1–14% more wire bits than S0 actually spent (S0 stops sending
   when it gives up, which lowers its spend), so it does not strictly dominate S0. SliceNet's repair gain is real but
   small: +0.0016 SSIM over linear concealment on 506 test images (concealment itself is worth +0.036). On Poor, and
   with a second or more to spare everywhere, joint design adds nothing over layered design. The warm start, not the
   Bayesian refinement, does most of the optimiser's work. The deadline-only mode overshoots on links slower than any
   stored network; the slow-link guard lifts it from 20% to 72% of images shown on a fresh held-out network, still
   short of 95%, so keep a bit budget there.
6. **Limits and next steps.** Simulated links only; SSIM/PSNR only (SSIM and PSNR agree: Spearman 0.998); tail-time
   tables are rough on bursty links. Next: measure the link with `netsim.probe` instead of being told it, and test on
   a real network.

## Questions you may get

**What is new here?** Five things, each with a test that could have failed (RESULTS.md, "At a glance"): loss-aware
repair for standard JPEG (C1), joint design under partial delivery (C2), exact decomposition with Bayesian refinement
(C3), a content-aware run-time policy (C4) and reproducible QoS simulation (C5). We do not claim a new network
architecture or a new optimisation algorithm.

**Is it better than existing systems?** It is better than the team's system on every network, and better than the best
single fixed setting on average over the held-out networks (on 3 of 5 individually), all on the same simulator, images
and seeds. We did not re-run published systems, so we make no claim against them.

**Why not just NSGA-II?** When the receiver waits for the whole file the problem separates, and all 99,144 settings can
be scored exactly in about half a second; no search can beat exact. Where deadlines couple the layers, each
evaluation costs seconds: on equal budgets of 80 NS-3-scored settings, warm-started qLogNEHVI reached NSGA-II's final
hypervolume after 20 evaluations on all three networks. With 3 runs per method that is an effect size (every warm run
beat every NSGA-II run), not a significance test. NSGA-II is kept as the baseline, not replaced blindly.

**Is SliceNet worth it?** Statistically yes, practically barely: +0.0016 SSIM on 506 test images, better than linear
concealment on 87% of them, and about level with classical Telea inpainting overall. The larger win in C1 is the
restart-marker layout itself: a lost packet costs a few rows instead of the whole image.

**Why SSIM?** SSIM and PSNR rank the settings almost identically (Spearman 0.998), so one quality objective is enough.

**Is it only tuned to these networks?** Five networks were held out, two of them added after the last design change
and never used to tune anything. The policy matched or beat the best fixed setting on average there (H4).

**Is the comparison fair to S0?** Both get the same deadline (S0's own 95th-percentile time) and bit budget (S0's own
spend) measured on the optimisation images, on the same test images and NS-3 seeds. S0's misses come from
stop-and-wait: one packet per round trip.
