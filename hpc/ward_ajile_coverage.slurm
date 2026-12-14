#!/bin/bash
#SBATCH --job-name=ward-ajile-coverage
#SBATCH --partition=main-cpu
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=03:00:00
#SBATCH --output=logs/%x_%j.out
# Reviewer 2.3: functional coverage of hand and arm motor cortex across the AJILE12 cohort.
# Reads slices of the session files in place rather than staging them: each job touches a few
# percent of 160 GB, so copying would add NFS traffic instead of removing it (howto section 2a).
set -e
WARD_CODE="$SLURM_SUBMIT_DIR"
source "$WARD_CODE/hpc/env_stage.sh" afnet_env3
source "$WARD_CODE/hpc/scratch_common.sh"

export AJILE_RAW="$HOME/data/ajile12"
cd "$WARD_CODE"
export PYTHONPATH="$PWD:$PYTHONPATH"
echo "[$(date +%T)] node $(hostname)  scratch=$SCRATCH"
"$PY" -u -m experiments.run_ajile_coverage
echo "[$(date +%T)] DONE"
