# Smart QoS image transmission.  `make quick` checks the setup, runs the tests and the NS-3 demo and rebuilds
# RESULTS.md from the shipped results (a few minutes).  `make reproduce` reruns every experiment from scratch
# (about 8 hours on 2 cores, roughly 2-3 hours on an 8-core laptop).  Images: $(SMARTQOS_DATA), default ./data.
PY ?= python3
NS3_DIR ?= $(HOME)/Documents/ns3-work/ns-3-dev
export NS3_DIR

# ------------------------------------------------------------------------------- transmission system
.PHONY: quick check ns3 demo-e2e report reproduce data more-data tables image-cache level1 validate transport \
        slicenet repair e2e level2 limits metrics tcp png j2k
quick: check test demo-e2e report
check:       ; $(PY) scripts/check_setup.py
ns3:         ; cp scratch/qos-image-arq.cc $(NS3_DIR)/scratch/ && cd $(NS3_DIR) && ./ns3 build qos-image-arq
demo-e2e:    ; $(PY) scripts/demo_e2e.py --network poor          # one Kodak image: team system vs proposed, through NS-3
report:      ; $(PY) scripts/report.py                           # RESULTS.md + outputs/figures/fig_*.png
more-data:   ; $(PY) scripts/get_more_data.py && $(PY) scripts/prepare_data.py
tables:      ; $(PY) scripts/build_tables.py                     # NS-3 transfer tables, 46,656 transfers per network
image-cache: ; $(PY) scripts/build_image_cache.py                # SSIM/PSNR/CPU for 50 images x 306 (q, r) x 3 receivers
level1:      ; $(PY) scripts/optimize_level1.py                  # exact fronts, S0 in NS-3, NSGA-II reference, policy table
validate:    ; $(PY) scripts/validate_tables.py                  # tables against direct NS-3 runs
transport:   ; $(PY) scripts/experiment_transport.py             # H6: selective repeat vs stop-and-wait
slicenet:    ; $(PY) scripts/train_slicenet.py                   # C1: loss-aware repair network and its control
repair:      ; $(PY) scripts/experiment_repair.py --split validation && $(PY) scripts/experiment_repair.py --split test
e2e:         ; $(PY) scripts/experiment_e2e.py                   # H4, H7 on held-out images and all networks
level2:      ; for n in poor unstable moderate; do $(PY) scripts/optimize_level2.py --network $$n || exit 1; done
limits:      ; $(PY) scripts/experiment_limits.py                # L1, L2: measured link (probe + passive) and per-image bit budget
metrics:     ; $(PY) scripts/experiment_metrics.py               # L3: receiver study under MS-SSIM, GMSD (and LPIPS if installed)
tcp:         ; $(PY) scripts/experiment_tcp.py                   # UDP selective repeat vs TCP (10 TCP configurations), transport and end to end
png:         ; $(PY) scripts/experiment_png.py                   # PNG / WebP-lossless vs JPEG, and a switch that sends lossless when it fits the deadline
j2k:         ; $(PY) scripts/experiment_j2k.py                   # upgrade: JPEG 2000 as a second codec (budget, bits free, D/2), about 12 minutes
reproduce: data more-data tables image-cache level1 validate transport slicenet repair e2e limits metrics tcp level2 report

# ------------------------------------------------------------------------------- receiver-side enhancement study
# One command per plan step.  `make all` reproduces the receiver study from the images with master seed 42.
.PHONY: data demo optimize opt-cache all e0 tune-classical dl-bank dl-search dl-ablations tune-hybrid evaluate stats figures dip test cache
all: e0 dl-bank dl-search tune-classical dl-ablations tune-hybrid evaluate stats figures optimize
e0:             ; $(PY) scripts/e0_decomposition.py
dl-bank:        ; $(PY) scripts/train_dl.py bank
dl-search:      ; $(PY) scripts/train_dl.py search
tune-classical: ; $(PY) scripts/tune_classical.py
dl-ablations:   ; $(PY) scripts/train_dl.py ablations
tune-hybrid:    ; $(PY) scripts/tune_hybrid.py
evaluate:       ; $(PY) scripts/evaluate.py
stats:          ; $(PY) scripts/stats.py
figures:        ; $(PY) scripts/figures.py
dip: stats figures optimize   # plan Day 15: regenerate every table and figure
data:           ; $(PY) scripts/get_data.py       # download all images + DnCNN-3 weights, SHA-256 checked
cache:          ; $(PY) scripts/build_cache.py build hybrid
opt-cache:      ; $(PY) scripts/build_opt_cache.py      # exact (image, q, r, enhancer) cache, ~12 min
optimize: opt-cache ; $(PY) scripts/run_optimization.py  # NSGA-II + PSO + grids over q, r and the enhancer
test:           ; $(PY) -m pytest -q tests
demo:           ; $(PY) scripts/demo.py 1 15 0.5   # one image, every enhancer, SSIM printed
