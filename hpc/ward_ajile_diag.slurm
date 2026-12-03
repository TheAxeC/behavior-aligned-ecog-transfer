#!/bin/bash
#SBATCH --job-name=ward-ajile-diag
#SBATCH --partition=main-gpu
#SBATCH --exclude=ctit088
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=06:00:00
#SBATCH --output=/home/faesayl/projects/ward/logs/%x_%j.out
# Diagnostic, not a paper result: the within-subject ceiling on AJILE12 across three target
# definitions, to separate a transfer failure from a mis-specified target.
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

SRC="$HOME/data/ajile12_cache"
[ -d "$SRC" ] || { echo "MISSING PREREQUISITE: $SRC" >&2; exit 1; }
export AJILE_CACHE="$SCRATCH/ajile12_cache"
mkdir -p "$AJILE_CACHE"; cp "$SRC"/* "$AJILE_CACHE/"

cd ~/projects/ward/code
export PYTHONPATH="$PWD:$PYTHONPATH"
echo "[$(date +%T)] node $(hostname)"
/usr/bin/python3 -u -m experiments.run_ajile_diag
echo "[$(date +%T)] DONE"
