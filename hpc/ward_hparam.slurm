#!/bin/bash
#SBATCH --job-name=ward-hparam
#SBATCH --partition=main-gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=12:00:00
#SBATCH --array=0-12
#SBATCH --output=/home/faesayl/projects/ward/logs/%x_%A_%a.out
#SBATCH --exclude=ctit088
# ctit088 is Ubuntu 24.04 with python3.12; the packed envs are built for python3.10, so
# every extension module fails to load there (verified 2026-08-18). hpc/env_guard.sh catches
# the same mismatch on any other node that drifts.
# Reviewer 1.4: hyperparameter sensitivity (filter rank R -> component dimension D=5R, TCN width,
# dilation range) with the calibration cost alongside the accuracy. One array task per config.
source "${SLURM_SUBMIT_DIR:-$HOME/projects/ward/code}/hpc/scratch.sh"
/usr/bin/python3 -c "import torch; print('torch', torch.__version__, 'cuda?', torch.cuda.is_available())"
/usr/bin/python3 -u -m experiments.run_hparam_grid "$SLURM_ARRAY_TASK_ID"
echo "[$(date +%T)] DONE"
