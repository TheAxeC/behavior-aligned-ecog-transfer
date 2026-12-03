#!/bin/bash
#SBATCH --job-name=ward-their-split
#SBATCH --partition=main-gpu
#SBATCH --exclude=ctit088
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=80G
#SBATCH --time=12:00:00
#SBATCH --output=/home/faesayl/projects/ward/logs/%x_%j.out
# Reviewer 1.3, from the side that does not depend on their code training: our decoder under their
# protocol, all nine subjects, their chronological split, their metric.
source "${SLURM_SUBMIT_DIR:-$HOME/projects/ward/code}/hpc/scratch.sh"
/usr/bin/python3 -c "import torch; print('torch', torch.__version__, 'cuda?', torch.cuda.is_available())"
/usr/bin/python3 -u -m experiments.run_their_split
echo "[$(date +%T)] DONE"
