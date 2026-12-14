#!/bin/bash
#SBATCH --job-name=ward-ajile-transfer
#SBATCH --partition=main-gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=16:00:00
#SBATCH --array=0-1
#SBATCH --output=logs/%x_%A_%a.out
# Reviewers 1.2 and 3.1, stage 2: leave-one-subject-out transfer on the AJILE12 cohort.
# Task 0 = behaviour-supervised alignment, task 1 = the no-correspondence baseline.
set -e
CONDS=(aligned first43)
COND=${CONDS[$SLURM_ARRAY_TASK_ID]}

WARD_CODE="$SLURM_SUBMIT_DIR"
source "$WARD_CODE/hpc/env_stage.sh" afnet_env3
source "$WARD_CODE/hpc/scratch_common.sh"

SRC="$HOME/data/ajile12_cache"
[ -d "$SRC" ] || { echo "MISSING PREREQUISITE: $SRC" >&2
                   echo "  fix: sbatch hpc/ward_ajile_prep.slurm and wait for it to finish" >&2
                   exit 1; }
export AJILE_CACHE="$SCRATCH/ajile12_cache"
mkdir -p "$AJILE_CACHE"
cp "$SRC"/* "$AJILE_CACHE/"

cd "$WARD_CODE"
export PYTHONPATH="$PWD:$PYTHONPATH"
echo "[$(date +%T)] node $(hostname)  cond=$COND  cache=$(du -sh "$AJILE_CACHE" | cut -f1)"
"$PY" -c "import torch; print('torch', torch.__version__, 'cuda?', torch.cuda.is_available())"
"$PY" -u -m experiments.run_ajile_transfer "$COND"
echo "[$(date +%T)] DONE"
