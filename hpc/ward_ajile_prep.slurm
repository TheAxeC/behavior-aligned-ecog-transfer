#!/bin/bash
#SBATCH --job-name=ward-ajile-prep
#SBATCH --partition=main-cpu
#SBATCH --exclude=ctit088
#SBATCH --cpus-per-task=16
#SBATCH --mem=128G
#SBATCH --time=12:00:00
#SBATCH --output=/home/faesayl/projects/ward/logs/%x_%j.out
# Reviewers 1.2 and 3.1, stage 1: reduce the AJILE12 session files to compact per-subject caches.
# The raw files are 8-20 GB each and 160 GB in total; nothing downstream reads them, so they are
# deletable once the caches are verified, which is a separate deliberate step, not done here.
set -e
ENV_STAGE=/local/$USER/corteg
mkdir -p "$ENV_STAGE"
( flock 9
  if [ ! -f "$ENV_STAGE/.ready" ]; then
    echo "[$(date +%T)] extracting corteg env to $ENV_STAGE ..."
    tar xzf ~/envs/corteg_env.tar.gz -C "$ENV_STAGE"; touch "$ENV_STAGE/.ready"
  fi
) 9>/tmp/corteg_env.lock
export PYTHONPATH="$ENV_STAGE/corteg_env/lib/python3.10/site-packages"
source "${SLURM_SUBMIT_DIR:-$HOME/projects/ward/code}/hpc/env_guard.sh"

source "${SLURM_SUBMIT_DIR:-$HOME/projects/ward/code}/hpc/scratch_common.sh"

# The session files are read once, in slices, so they are NOT staged: copying 160 GB to read a few
# percent of it would add NFS traffic rather than remove it (howto section 2a).
export AJILE_RAW="$HOME/data/ajile12"
export AJILE_CACHE="$SCRATCH/ajile12_cache"

cd ~/projects/ward/code
export PYTHONPATH="$PWD:$PYTHONPATH"
echo "[$(date +%T)] node $(hostname)  scratch=$SCRATCH"

/usr/bin/python3 -u -m experiments.run_ajile_prep "$AJILE_CACHE"

DEST="$HOME/data/ajile12_cache"
mkdir -p "$DEST"
cp -r "$AJILE_CACHE/." "$DEST/"
echo "[$(date +%T)] caches at $DEST ($(du -sh "$DEST" | cut -f1))"
ls -la "$DEST"
