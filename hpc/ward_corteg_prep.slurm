#!/bin/bash
#SBATCH --job-name=ward-corteg-prep
#SBATCH --partition=main-cpu
#SBATCH --cpus-per-task=16
#SBATCH --mem=128G
#SBATCH --time=08:00:00
#SBATCH --output=logs/%x_%j.out
# Reviewer 1.3, stage 1: rebuild the Stanford recordings in CORTEG's own input format under OUR
# 65/15/20 split, using their feature extractor unmodified. CPU only; the windows are large, so the
# build happens on node-local NVMe and is copied to ~/data at the end.
set -e
WARD_CODE="$SLURM_SUBMIT_DIR"
source "$WARD_CODE/hpc/env_stage.sh" corteg_env
source "$WARD_CODE/hpc/scratch_common.sh"

export WARD_DATA="$SCRATCH/stanford_fingerflex"
mkdir -p "$WARD_DATA"
cp -r ~/data/stanford_fingerflex/*/ "$WARD_DATA/"
export CORTEG_REPO="${CORTEG_REPO:-$WARD_CODE/../external/CORTEG}"

cd "$WARD_CODE"
export PYTHONPATH="$PWD:$PYTHONPATH"
echo "[$(date +%T)] node $(hostname)  scratch=$SCRATCH"

OUT="$SCRATCH/corteg_stanford_ourprotocol"
"$PY" -u -m experiments.run_corteg_prep "$OUT"

DEST="$HOME/data/corteg_stanford_ourprotocol"
mkdir -p "$DEST"
cp -r "$OUT/." "$DEST/"
echo "[$(date +%T)] copied $(du -sh "$DEST" | cut -f1) to $DEST"
echo "[$(date +%T)] DONE"
