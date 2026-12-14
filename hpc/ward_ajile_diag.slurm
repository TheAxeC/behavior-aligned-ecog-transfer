#!/bin/bash
#SBATCH --job-name=ward-ajile-diag
#SBATCH --partition=main-gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=06:00:00
#SBATCH --output=logs/%x_%j.out
# Diagnostic, not a paper result: the within-subject ceiling on AJILE12 across three target
# definitions, to separate a transfer failure from a mis-specified target.
set -e
WARD_CODE="$SLURM_SUBMIT_DIR"
source "$WARD_CODE/hpc/env_stage.sh" afnet_env3
source "$WARD_CODE/hpc/scratch_common.sh"

SRC="$HOME/data/ajile12_cache"
[ -d "$SRC" ] || { echo "MISSING PREREQUISITE: $SRC" >&2; exit 1; }
export AJILE_CACHE="$SCRATCH/ajile12_cache"
mkdir -p "$AJILE_CACHE"; cp "$SRC"/* "$AJILE_CACHE/"

cd "$WARD_CODE"
export PYTHONPATH="$PWD:$PYTHONPATH"
echo "[$(date +%T)] node $(hostname)"
"$PY" -u -m experiments.run_ajile_diag
echo "[$(date +%T)] DONE"
