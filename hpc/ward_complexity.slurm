#!/bin/bash
#SBATCH --job-name=ward-complexity
#SBATCH --partition=main-gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=01:00:00
#SBATCH --output=logs/%x_%j.out
# Reviewer 1.6: parameters, FLOPs, latency and peak GPU memory for the decoder and the baselines.
source "$SLURM_SUBMIT_DIR/hpc/scratch.sh" || exit 1
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || true
"$PY" -u -m experiments.run_complexity
echo "[$(date +%T)] DONE"
