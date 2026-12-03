#!/bin/bash
#SBATCH --job-name=ward-complexity
#SBATCH --partition=main-gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=01:00:00
#SBATCH --output=/home/faesayl/projects/ward/logs/%x_%j.out
#SBATCH --exclude=ctit088
# ctit088 is Ubuntu 24.04 with python3.12; the packed envs are built for python3.10, so
# every extension module fails to load there (verified 2026-08-18). hpc/env_guard.sh catches
# the same mismatch on any other node that drifts.
# Reviewer 1.6: parameters, FLOPs, latency and peak GPU memory for the decoder and the baselines.
source "${SLURM_SUBMIT_DIR:-$HOME/projects/ward/code}/hpc/scratch.sh"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || true
/usr/bin/python3 -u -m experiments.run_complexity
echo "[$(date +%T)] DONE"
