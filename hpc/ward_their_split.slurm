#!/bin/bash
#SBATCH --job-name=ward-their-split
#SBATCH --partition=main-gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=80G
#SBATCH --time=12:00:00
#SBATCH --output=logs/%x_%j.out
# Reviewer 1.3, from the side that does not depend on their code training: our decoder under their
# protocol, all nine subjects, their chronological split, their metric.
source "$SLURM_SUBMIT_DIR/hpc/scratch.sh" || exit 1
"$PY" -c "import torch; print('torch', torch.__version__, 'cuda?', torch.cuda.is_available())"
"$PY" -u -m experiments.run_their_split
echo "[$(date +%T)] DONE"
