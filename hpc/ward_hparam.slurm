#!/bin/bash
#SBATCH --job-name=ward-hparam
#SBATCH --partition=main-gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=12:00:00
#SBATCH --array=0-12
#SBATCH --output=logs/%x_%A_%a.out
# Reviewer 1.4: hyperparameter sensitivity (filter rank R -> component dimension D=5R, TCN width,
# dilation range) with the calibration cost alongside the accuracy. One array task per config.
source "$SLURM_SUBMIT_DIR/hpc/scratch.sh" || exit 1
"$PY" -c "import torch; print('torch', torch.__version__, 'cuda?', torch.cuda.is_available())"
"$PY" -u -m experiments.run_hparam_grid "$SLURM_ARRAY_TASK_ID"
echo "[$(date +%T)] DONE"
