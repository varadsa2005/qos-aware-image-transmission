# Audit measurements

These scripts produced every measured number in the research upgrade plan (Sections 2D, 3, 5, 6 and 9).
They only read the project; nothing in `smartqos_dl/`, `scripts/` or the NS-3 programs is changed.
Results are in `audit/results/`, exactly as reported in the plan.

## Setup

Run from the project root, inside the project's virtual environment.

```bash
# image data for time_stages.py (skip if data/kodak already exists)
python scripts/get_data.py

# only for the Bayesian runs in mobo_compare.py
uv pip install botorch

# only for the NS-3 scripts: the team's program must be built once
export NS3_DIR=~/Documents/ns3-work/ns-3-dev
cd $NS3_DIR && ./ns3 build qos-image-transfer-real && cd -
```

`outputs/opt/cache_opt.npz` is the image-side cache every optimiser result was computed from; it is included so
the numbers reproduce exactly. `time_stages.py` also needs the tuned receiver settings in `outputs/tuning/`
(written by the project's normal run, e.g. `python scripts/tune_classical.py`).

## Scripts

| Script | What it measures | Output in `audit/results/` | Time on our machine |
| --- | --- | --- | --- |
| `ns3_pilot.py` | The team's adaptive pilot through NS-3 (README: 793.23, 1,774.06, 2,009.86 ms), its goodput, and the 800 kB stop-and-wait figures | `ns3_pilot.json` | 10 s |
| `time_stages.py` | Cost of encode/decode, each receiver, SSIM and PSNR at 768 × 512 and 2040 × 1356, one thread, idle machine | `stage_costs.json` | 1 min |
| `ns3_costs.py` | One NS-3 transfer: built binary against `./ns3 run` | `ns3_costs.json` | 1 min |
| `ns3_validate.py` | The stop-and-wait model (`sw_model.py`) against 3,800 NS-3 runs | `sw_model_validation.json` | 1 min on 2 cores |
| `joint_exact.py` | The team's five-variable problem: exact enumeration against NSGA-II at 8 to 4,880 evaluations | `joint_exact.json` | 1 min |
| `joint_vs_decoupled.py` | Whether the joint problem decomposes; what a fixed transport, no repair or always-hybrid lose; the threshold controller against the exact front | `joint_vs_decoupled.json` | 2 min |
| `receiver_aware.py` | Whether the sender must know the receiver repairs | `receiver_aware.json` | 5 s |
| `compare_optimizers.py` | Image-side optimisers at 220 and 4,880 evaluations, 10 seeds, with tests | `optimizer_comparison.json`, `optimizer_comparison_runs.csv`, `fig_optimizer_convergence.png` | 15 min |
| `run_mobo.sh` | Small-budget study (100 evaluations): qLogNEHVI, qLogNParEGO, NSGA-II, MOPSO, Sobol | `mobo_runs.jsonl`, `mobo_summary.json` | about 60 min on 2 cores |
| `feasibility.py` | The large-scale budget of Section 9, from `stage_costs.json` and `ns3_costs.json` | `feasibility.json` | instant |

```bash
python audit/ns3_pilot.py
python audit/time_stages.py
python audit/ns3_costs.py
python audit/ns3_validate.py
python audit/joint_exact.py
python audit/joint_vs_decoupled.py
python audit/receiver_aware.py
python audit/compare_optimizers.py
bash audit/run_mobo.sh
python audit/feasibility.py
```

Times were measured on 2 vCPU with 8 GB RAM and no GPU; a laptop will differ, so rerun `time_stages.py` and
`feasibility.py` there before planning the large runs.

## Modules

- `_paths.py`: project root, results folder, `NS3_DIR` and the built NS-3 binary.
- `audited_optimizers.py`: NSGA-II with mixed-variable operators and no repeated settings, MOPSO with an
  external archive, Sobol sampling, uncapped objectives, ideal–nadir normalisation, IGD+ and A12. It imports the
  project's own optimisers unchanged.
- `sw_model.py`: closed-form model of the team's stop-and-wait program (completion probability, duration, wire bytes).
- `fastnd.py`: O(n log n) three-objective non-dominated filter, used for the 469,560-setting fronts.
