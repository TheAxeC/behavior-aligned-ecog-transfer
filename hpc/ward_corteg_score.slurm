#!/bin/bash
#SBATCH --job-name=ward-corteg-score
#SBATCH --partition=main-gpu
#SBATCH --exclude=ctit088
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=06:00:00
#SBATCH --output=/home/faesayl/projects/ward/logs/%x_%j.out
# Reviewer 1.3, stage 3: score CORTEG and our decoder at the SAME instants of the same held-out
# slice. Recomputes our prediction here so both sides come from one run, one split, one metric.
set -e
source "${SLURM_SUBMIT_DIR:-$HOME/projects/ward/code}/hpc/scratch.sh"
export CORTEG_DATA_ROOT="$HOME/data/corteg_stanford_ourprotocol"
/usr/bin/python3 -c "import torch; print('torch', torch.__version__, 'cuda?', torch.cuda.is_available())"
/usr/bin/python3 -u -m experiments.run_corteg_score "$HOME/projects/ward/results/corteg"
echo "[$(date +%T)] DONE"
