#!/bin/bash
set -e
export OMP_NUM_THREADS=4
export MKL_NUM_THREADS=4

run_pair() {
  local seed_a=$1
  local seed_b=$2
  echo "=== Running pair: $seed_a / $seed_b ==="
  CUDA_VISIBLE_DEVICES=0 PYTHONHASHSEED=$seed_a python orchestrator-seed.py \
    --model Qwen/CodeQwen1.5-7B-Chat \
    --dataset subset_60.jsonl --out_dir runs --seed $seed_a \
    --max_iterations 20 --target_coverage 85 &
  CUDA_VISIBLE_DEVICES=1 PYTHONHASHSEED=$seed_b python orchestrator-seed.py \
    --model Qwen/CodeQwen1.5-7B-Chat \
    --dataset subset_60.jsonl --out_dir runs --seed $seed_b \
    --max_iterations 20 --target_coverage 85 &
  wait
}

run_pair 101 102
run_pair 103 104
run_pair 105 106

echo "=== All seed runs complete ==="