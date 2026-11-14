#!/bin/bash

# SAMP Sensitivity Experiment Runner
# Evaluates aggregation overhead under different client scales

echo "=========================================="
echo "SAMP Sensitivity Experiment"
echo "=========================================="

# Default parameters
DATASET=${DATASET:-MNIST}
N_RUNS=${N_RUNS:-5}
CUDA=${CUDA:-True}

# Run sensitivity experiment
python samp_sensitivity.py \
    --dataset $DATASET \
    --batch-size 64 \
    --lr 0.001 \
    --algorithm paillier \
    --enc \
    --use_threshold \
    --isBatch \
    --enc_batch_size 4096 \
    --quan_bits 16 \
    --cuda $CUDA \
    --data_dir data_dir/ \
    --log_dir log \
    --seed 42 \
    --n_runs $N_RUNS

echo "=========================================="
echo "Experiment completed!"
echo "Results saved to log/samp_sensitivity_results.txt"
echo "=========================================="

