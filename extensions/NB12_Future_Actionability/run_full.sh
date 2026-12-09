#!/bin/bash
set -e
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
pids=()
for seed in 11 23; do python full_future_td3.py --mode severity_priority --seed $seed --epochs 8 --updates 60 > full_future_results/seed_${seed}.log 2>&1 & pids+=($!); done
for pid in "${pids[@]}"; do wait "$pid"; done
python full_future_td3.py --benchmark > full_future_results/benchmark.log 2>&1
touch full_future_results/DONE
