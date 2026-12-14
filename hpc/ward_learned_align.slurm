#!/bin/bash
#SBATCH --job-name=ward-learned-align
#SBATCH --partition=main-gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=20:00:00
#SBATCH --array=0-3
#SBATCH --output=logs/%x_%A_%a.out
# Reviewer 1.5 / 2.2: fixed correlation filter vs learnable, nonlinear, and random-init alignment
# heads. One array task per head (fixed, learned, nonlinear, random).
source "$SLURM_SUBMIT_DIR/hpc/scratch.sh" || exit 1
"$PY" -c "import torch; print('torch', torch.__version__, 'cuda?', torch.cuda.is_available())"
"$PY" -u -m experiments.run_learned_align "$SLURM_ARRAY_TASK_ID"
echo "[$(date +%T)] DONE"
