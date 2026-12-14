#!/bin/bash
#SBATCH --job-name=ward-corteg-score
#SBATCH --partition=main-gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=06:00:00
#SBATCH --output=logs/%x_%j.out
# Reviewer 1.3, stage 3: score CORTEG and our decoder at the SAME instants of the same held-out
# slice. Recomputes our prediction here so both sides come from one run, one split, one metric.
set -e
source "$SLURM_SUBMIT_DIR/hpc/scratch.sh" || exit 1
export CORTEG_DATA_ROOT="$HOME/data/corteg_stanford_ourprotocol"
"$PY" -c "import torch; print('torch', torch.__version__, 'cuda?', torch.cuda.is_available())"
"$PY" -u -m experiments.run_corteg_score "$WARD_CODE/../results/corteg"
echo "[$(date +%T)] DONE"
