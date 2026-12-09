#!/bin/bash
set -e
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
pids=()
for mode in aligned severity_priority; do for seed in 11 23; do python reward_td3.py --mode $mode --seed $seed --epochs 4 --updates 40 > reward_results/${mode}_${seed}.log 2>&1 & pids+=($!); done; done
for pid in "${pids[@]}"; do wait "$pid"; done
python reward_td3.py --benchmark > reward_results/benchmark.log 2>&1
touch reward_results/DONE
