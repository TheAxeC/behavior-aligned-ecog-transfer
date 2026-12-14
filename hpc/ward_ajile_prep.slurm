#!/bin/bash
#SBATCH --job-name=ward-ajile-prep
#SBATCH --partition=main-cpu
#SBATCH --cpus-per-task=16
#SBATCH --mem=128G
#SBATCH --time=12:00:00
#SBATCH --output=logs/%x_%j.out
# Reviewers 1.2 and 3.1, stage 1: reduce the AJILE12 session files to compact per-subject caches.
# The raw files are 8-20 GB each and 160 GB in total; nothing downstream reads them, so they are
# deletable once the caches are verified, which is a separate deliberate step, not done here.
set -e
WARD_CODE="$SLURM_SUBMIT_DIR"
source "$WARD_CODE/hpc/env_stage.sh" corteg_env
source "$WARD_CODE/hpc/scratch_common.sh"

# The session files are read once, in slices, so they are NOT staged: copying 160 GB to read a few
# percent of it would add NFS traffic rather than remove it (howto section 2a).
export AJILE_RAW="$HOME/data/ajile12"
export AJILE_CACHE="$SCRATCH/ajile12_cache"

cd "$WARD_CODE"
export PYTHONPATH="$PWD:$PYTHONPATH"
echo "[$(date +%T)] node $(hostname)  scratch=$SCRATCH"

"$PY" -u -m experiments.run_ajile_prep "$AJILE_CACHE"

DEST="$HOME/data/ajile12_cache"
mkdir -p "$DEST"
cp -r "$AJILE_CACHE/." "$DEST/"
echo "[$(date +%T)] caches at $DEST ($(du -sh "$DEST" | cut -f1))"
ls -la "$DEST"
