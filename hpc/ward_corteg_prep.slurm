#!/bin/bash
#SBATCH --job-name=ward-corteg-prep
#SBATCH --partition=main-cpu
#SBATCH --cpus-per-task=16
#SBATCH --mem=128G
#SBATCH --time=08:00:00
#SBATCH --output=/home/faesayl/projects/ward/logs/%x_%j.out
#SBATCH --exclude=ctit088
# ctit088 is Ubuntu 24.04 with python3.12; the packed envs are built for python3.10, so
# every extension module fails to load there (verified 2026-08-18). hpc/env_guard.sh catches
# the same mismatch on any other node that drifts.
# Reviewer 1.3, stage 1: rebuild the Stanford recordings in CORTEG's own input format under OUR
# 65/15/20 split, using their feature extractor unmodified. CPU only; the windows are large, so the
# build happens on node-local NVMe and is copied to ~/data at the end.
set -e
ENV_STAGE=/local/$USER/corteg
mkdir -p "$ENV_STAGE"
( flock 9
  if [ ! -f "$ENV_STAGE/.ready" ]; then
    echo "[$(date +%T)] extracting corteg env to $ENV_STAGE ..."
    tar xzf ~/envs/corteg_env.tar.gz -C "$ENV_STAGE"
    touch "$ENV_STAGE/.ready"
  fi
) 9>/tmp/corteg_env.lock
export PYTHONPATH="$ENV_STAGE/corteg_env/lib/python3.10/site-packages"
source "${SLURM_SUBMIT_DIR:-$HOME/projects/ward/code}/hpc/env_guard.sh"

source "${SLURM_SUBMIT_DIR:-$HOME/projects/ward/code}/hpc/scratch_common.sh"

export WARD_DATA="$SCRATCH/stanford_fingerflex"
mkdir -p "$WARD_DATA"
cp -r ~/data/stanford_fingerflex/*/ "$WARD_DATA/"
export CORTEG_REPO="$HOME/projects/ward/external/CORTEG"

cd ~/projects/ward/code
export PYTHONPATH="$PWD:$PYTHONPATH"
echo "[$(date +%T)] node $(hostname)  scratch=$SCRATCH"

OUT="$SCRATCH/corteg_stanford_ourprotocol"
/usr/bin/python3 -u -m experiments.run_corteg_prep "$OUT"

DEST="$HOME/data/corteg_stanford_ourprotocol"
mkdir -p "$DEST"
cp -r "$OUT/." "$DEST/"
echo "[$(date +%T)] copied $(du -sh "$DEST" | cut -f1) to $DEST"
echo "[$(date +%T)] DONE"
