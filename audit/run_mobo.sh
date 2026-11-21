#!/bin/bash
# Small-budget optimiser study (100 evaluations): 10 seeds of each evolutionary method and Sobol, 5 seeds of
# qLogNEHVI and 3 of qLogNParEGO.  The Bayesian runs take about 17 minutes each on one core.
cd "$(dirname "$0")/.."
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
rm -f audit/results/mobo_runs.jsonl
for m in sobol nsga2 nsga2_mixed mopso; do for s in 0 1 2 3 4 5 6 7 8 9; do python audit/mobo_compare.py $m $s 100; done; done
(for s in 0 2 4; do python audit/mobo_compare.py qlognehvi $s 100; done; python audit/mobo_compare.py qlognparego 1 100) &
(for s in 1 3; do python audit/mobo_compare.py qlognehvi $s 100; done; for s in 0 2; do python audit/mobo_compare.py qlognparego $s 100; done) &
wait
python audit/aggregate_mobo.py
