#!/bin/bash
#SBATCH --job-name=ward-waygal-prep
#SBATCH --partition=main-cpu
#SBATCH --exclude=ctit088
#SBATCH --cpus-per-task=16
#SBATCH --mem=128G
#SBATCH --time=08:00:00
#SBATCH --output=/home/faesayl/projects/ward/logs/%x_%j.out
# Reviewers 1.2 and 3.1: build the WAY-EEG-GAL caches. Unpacking and filtering happen on node-local
# NVMe; only the compact caches go back to home.
set -e
ENV_STAGE=/local/$USER/afnet3
mkdir -p "$ENV_STAGE"
( flock 9
  if [ ! -f "$ENV_STAGE/.ready" ]; then
    tar xzf ~/envs/afnet_env3.tar.gz -C "$ENV_STAGE"; touch "$ENV_STAGE/.ready"
  fi
) 9>/tmp/afnet_env3.lock
export PYTHONPATH="$ENV_STAGE/afnet_env/lib/python3.10/site-packages"
source "${SLURM_SUBMIT_DIR:-$HOME/projects/ward/code}/hpc/env_guard.sh"

source "${SLURM_SUBMIT_DIR:-$HOME/projects/ward/code}/hpc/scratch_common.sh"

export WAYGAL_RAW="$HOME/data/way-eeg-gal"
OUT="$SCRATCH/way-eeg-gal_cache"
cd ~/projects/ward/code
export PYTHONPATH="$PWD:$PYTHONPATH"
echo "[$(date +%T)] node $(hostname)  scratch=$SCRATCH"
/usr/bin/python3 -u -m experiments.run_waygal_prep "$OUT" "$SCRATCH/unpack"

DEST="$HOME/data/way-eeg-gal_cache"
mkdir -p "$DEST"; cp -r "$OUT/." "$DEST/"
echo "[$(date +%T)] caches at $DEST ($(du -sh "$DEST" | cut -f1))"
