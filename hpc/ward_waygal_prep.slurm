#!/bin/bash
#SBATCH --job-name=ward-waygal-prep
#SBATCH --partition=main-cpu
#SBATCH --cpus-per-task=16
#SBATCH --mem=128G
#SBATCH --time=08:00:00
#SBATCH --output=logs/%x_%j.out
# Reviewers 1.2 and 3.1: build the WAY-EEG-GAL caches. Unpacking and filtering happen on node-local
# NVMe; only the compact caches go back to home.
set -e
WARD_CODE="$SLURM_SUBMIT_DIR"
source "$WARD_CODE/hpc/env_stage.sh" afnet_env3
source "$WARD_CODE/hpc/scratch_common.sh"

export WAYGAL_RAW="$HOME/data/way-eeg-gal"
OUT="$SCRATCH/way-eeg-gal_cache"
cd "$WARD_CODE"
export PYTHONPATH="$PWD:$PYTHONPATH"
echo "[$(date +%T)] node $(hostname)  scratch=$SCRATCH"
"$PY" -u -m experiments.run_waygal_prep "$OUT" "$SCRATCH/unpack"

DEST="$HOME/data/way-eeg-gal_cache"
mkdir -p "$DEST"; cp -r "$OUT/." "$DEST/"
echo "[$(date +%T)] caches at $DEST ($(du -sh "$DEST" | cut -f1))"
