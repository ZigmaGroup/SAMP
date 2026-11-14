#!/bin/bash
# Script to run sensitivity experiment

echo "Starting Sensitivity Experiment for SecureAgg"
echo "=============================================="

python sensitivity_experiment.py \
    --dataset MNIST \
    --batch-size 64 \
    --lr 0.001 \
    --algorithm ckks \
    --enc True \
    --use_threshold True \
    --isBatch True \
    --enc_batch_size 4096 \
    --cuda \
    --data_dir data_dir/ \
    --log_dir log/ \
    --seed 42 \
    --n_runs 3

echo "Experiment completed. Check log/sensitivity_results.txt for results."

