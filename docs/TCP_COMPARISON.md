# UDP selective repeat or TCP? Measured

The project sends images with its own selective-repeat ARQ over UDP. TCP is also reliable, so the question is
not whether the image arrives but whether it arrives **before its deadline**. To answer it, the NS-3 program
(`scratch/qos-image-arq.cc`) gained a TCP mode, `--transport=tcp`. It runs the same networks, error models,
queues and cross-traffic, with ns-3's own TCP. `make tcp` (`scripts/experiment_tcp.py`) runs every number below
in about 15 minutes on 2 cores. Results are in `outputs/tcp/`.

## What was compared

**TCP configurations (10).**
- Variants: Cubic (ns-3's default), NewReno, BBR, and Westwood+ (designed for wireless loss).
- Minimum retransmission timeout: 1 s (RFC 6298) or 200 ms (Linux).
- Connection: Cubic was run both with a new connection per image (the handshake counts towards the time) and on
  a connection that is already open. The other variants were run on an open connection only.
- Every configuration has SACK, timestamps, an initial window of 10 segments and a 1 s SYN timeout.

**UDP transports.**
- The team's stop-and-wait (S0).
- This project's selective repeat with a window of 16 or 64 packets and 3 retries.

**Two TCP configurations are carried into the end-to-end test.**
- **Standard TCP**: Cubic, 1 s minimum timeout, new connection.
- **Best TCP**: BBR, 200 ms minimum timeout, open connection. It had the lowest 95th-percentile time on the five
  stored networks, and was chosen on those networks only.

## 1. Transport: 4 file sizes x 10 networks x 100 runs, 1,024-byte packets

| | delivered | t95 compared with UDP selective repeat (geometric mean, 40 cells) | cells faster than UDP SR | wire bytes per file byte |
|---|---|---|---|---|
| S0 stop-and-wait (UDP) | 21-100% | about 10x slower (median) | 0 | 1.05 |
| UDP selective repeat, w = 16 | 98-100% | reference | - | 1.18 |
| Standard TCP | 99-100% | 1.83x slower | 1 of 40 | 1.09 |
| Best TCP (BBR, open connection) | 99-100% | 1.15x slower (1.01x against w = 16 alone) | 10 of 40 (16 against w = 16) | 1.11 |

**8 of the 10 TCP configurations beat stop-and-wait in 39 of 40 cells.** The other two (NewReno and Westwood+
with a 200 ms timeout) did so in 34 and 33. The team system's real weakness is stop-and-wait, not UDP.

**TCP needs no tuning.** A UDP window of 64 overflows the queue on slow links: on Unseen C and E at 300 kB it
delivered 0%, while TCP's congestion control adapts by itself. This is why the optimiser chooses the UDP window
for each network.

**TCP is slower in the tail.** The extra time comes from four sources:
- the handshake (one round trip; on lossy links a lost SYN costs a further 1 s);
- slow start from 10 segments;
- the 1 s minimum timeout;
- treating every random loss as congestion, which halves the sending rate.

**t95 in ms at 30 kB** (close to the policy's typical file of 5-50 kB):

| network | S0 | UDP SR (best window) | standard TCP | best TCP |
|---|---:|---:|---:|---:|
| Good | 1,116 | 54 | 79 | 58 |
| Moderate | 5,078 | 444 | 1,433 | 594 |
| Poor | 9,413 | 1,722 | 2,279 | 1,403 |
| Congested | 9,170 | 1,147 | 2,141 | 2,180 |
| Unstable | 8% never arrive | 679 | 1,809 | 925 |
| Unseen A | 8% never arrive | 660 | 1,709 | 975 |
| Unseen B | 2,707 | 261 | 400 | 330 |
| Unseen C | 12,705 | 2,348 | 2,949 | 2,200 |
| Unseen D | 9,401 | 684 | 2,048 | 1,191 |
| Unseen E | 16% never arrive | 2,616 | 5,476 | 3,566 |

## 2. End to end: 60 held-out test images x 4 seeds x 10 networks, at S0's own deadline D

All systems below are told the link, so that only the transport differs. "Ours" uses the same chooser with the
same per-image bit budget; only its transfer tables come from UDP or TCP runs. Each cell gives mean SSIM, then the
share of images shown in time, then bits relative to S0.

| network | S0 | S0 + standard TCP | S0 + best TCP | Ours (UDP) | Ours + standard TCP | Ours + best TCP |
|---|---|---|---|---|---|---|
| Good | 0.639, 66% | 0.969, 100%, 1.11x | 0.969, 100%, 1.11x | 0.959, 100%, 0.86x | 0.959, 100%, 0.86x | 0.959, 100%, 0.86x |
| Moderate | 0.545, 62% | 0.876, 100%, 1.14x | 0.876, 100%, 1.14x | 0.859, 100%, 0.91x | 0.858, 100%, 0.90x | 0.858, 100%, 0.90x |
| Poor | 0.540, 71% | 0.755, 100%, 1.07x | 0.755, 100%, 1.07x | 0.728, 100%, 0.89x | 0.726, 100%, 0.85x | 0.726, 100%, 0.85x |
| Congested | 0.650, 86% | 0.755, 100%, 1.01x | 0.750, 99%, 1.09x | 0.751, 100%, 0.95x | 0.753, 100%, 0.99x | 0.738, 100%, 0.96x |
| Unstable | 0.424, 55% | 0.629, 83%, 1.18x | 0.755, 100%, 1.22x | 0.725, 100%, 0.93x | 0.565, 87%, 0.71x | 0.722, 100%, 0.94x |
| Unseen A | 0.424, 55% | 0.629, 83%, 1.19x | 0.753, 100%, 1.23x | 0.714, 100%, 0.90x | 0.560, 78%, 0.90x | 0.693, 100%, 0.82x |
| Unseen B | 0.696, 79% | 0.876, 100%, 1.08x | 0.876, 100%, 1.08x | 0.855, 99%, 0.91x | 0.861, 100%, 0.89x | 0.861, 100%, 0.89x |
| Unseen C | 0.473, 62% | 0.755, 100%, 1.13x | 0.755, 100%, 1.13x | 0.720, 99%, 0.97x | 0.573, 100%, 0.48x | 0.722, 100%, 0.92x |
| Unseen D | 0.483, 63% | 0.755, 100%, 1.16x | 0.755, 100%, 1.16x | 0.712, 100%, 0.86x | 0.704, 100%, 0.85x | 0.711, 100%, 0.84x |
| Unseen E | 0.429, 56% | 0.741, 98%, 1.23x | 0.750, 99%, 1.23x | 0.710, 100%, 1.23x | 0.461, 100%, 0.21x | 0.695, 99%, 0.88x |

**UDP against standard TCP** (same chooser, same budget).
- Within 0.009 on the other six networks (Good, Moderate, Poor, Congested, Unseen B and D), where the chooser picked similar files.
- UDP far ahead on Unstable (+0.161), Unseen A (+0.154), Unseen C (+0.147) and Unseen E (+0.249).
- Every one of those intervals is above zero.

**UDP against best TCP.**
- UDP ahead by 0.000 to 0.021 on 8 networks, significant on 6 of them: Moderate, Congested, Unstable, A, D and E.
- TCP ahead on Unseen B (-0.006) and C (-0.002); neither interval excludes zero.
- On Unseen E the UDP policy spends 1.23x S0's bits, so its +0.015 there is not at equal bits.

**The team's file over TCP.**
- It shows 98-100% of images with the best TCP, and higher SSIM than our budgeted policy.
- But it spends 1.07-1.23x S0's bits. S0 spends less only because it gives up on 14-45% of images.

## 3. Two checks with the best TCP

**Equal bits.** Every system gets exactly the bits that S0 + best TCP spent on each image. This asks whether the
optimiser is still worth having once TCP replaces stop-and-wait.

- **Our system (optimiser + UDP SR) against S0's settings over the best TCP:** -0.018 to +0.015 SSIM.
  - Better on Moderate, Congested and Unstable.
  - Worse on Good (by 0.001), Poor, Unseen C and D.
  - Not significant on A, B and E.
- **The optimiser alone**, with both systems over the best TCP: -0.041 to +0.002.
  - The optimiser is worse on 6 networks; on the other 4 the difference is not significant.
  - Over TCP it also spends less than the budget (0.78-0.99x).

At a generous deadline and equal bits, the team's hand-set operating points are about as good as the
optimiser's. The optimiser earns its place when time is short (next check) and when it must fit a smaller budget.

**Half of S0's deadline.** This uses the usual per-image budget.

- **UDP SR against best TCP**, same chooser:
  - Poor +0.084, Congested +0.043, Unseen A +0.072, C +0.195, D +0.047 and E +0.151, with every interval above zero.
  - Moderate +0.0015, also significant.
  - Unstable +0.013 and B -0.006, neither significant; Good is a tie.
- **Against S0 + best TCP**, which spends more bits:
  - UDP is ahead on Poor, Congested, Unseen C (+0.113) and E (+0.021), where S0's large files miss the deadline
    (79-96% shown).
  - UDP is behind by 0.010-0.040 on the other six networks, while using 0.54-0.91x the bits.

## What this means

1. **Reliability is not the difference.** TCP delivered 99-100% of files. So did selective repeat with a sensible
   window.
2. **The deadline is the difference.** Standard TCP's 95th-percentile time is 1.8x that of selective repeat.
   Tuned TCP (BBR on an open connection) is close to it at a generous deadline, but behind it by up to 0.20 SSIM
   when the deadline is halved.
3. **Most of the gain over the team's system comes from leaving stop-and-wait.** Any reliable windowed transport
   does that, TCP included. A fair statement is: selective repeat over UDP is the faster option, and its advantage
   over the best TCP matters on slow, lossy or tight-deadline links. On fast links with a generous deadline,
   tuned TCP is just as good.
4. **What TCP does better:**
   - congestion control, which keeps it fair to other traffic (the UDP ARQ has a fixed window chosen per network
     and no congestion control);
   - fewer extra bytes (1.09-1.11x against 1.18x);
   - it works through firewalls and NAT;
   - it needs no tuning.
5. **Simulator caveat.** ns-3's TCP has no RACK or Tail Loss Probe. Linux has both, and they shorten the tail
   after a lost last packet, so real Linux TCP may be somewhat faster than measured here. QUIC was not tested.

**A possible next step.** On small files the UDP ARQ starts with a 500 ms timeout, while an open TCP connection
already knows the round trip. TCP was faster in some small-file cells (Moderate and Unseen B at 10 kB) for this
reason. Seeding the ARQ's first timeout from the probe's round trip would remove that gap.
