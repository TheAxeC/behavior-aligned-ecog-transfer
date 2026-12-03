#!/bin/bash
#SBATCH --job-name=ward-ajile-transfer
#SBATCH --partition=main-gpu
#SBATCH --exclude=ctit088
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=16:00:00
#SBATCH --array=0-1
#SBATCH --output=/home/faesayl/projects/ward/logs/%x_%A_%a.out
# Reviewers 1.2 and 3.1, stage 2: leave-one-subject-out transfer on the AJILE12 cohort.
# Task 0 = behaviour-supervised alignment, task 1 = the no-correspondence baseline.
set -e
CONDS=(aligned first43)
COND=${CONDS[$SLURM_ARRAY_TASK_ID]}

ENV_STAGE=/local/$USER/afnet3
mkdir -p "$ENV_STAGE"
( flock 9
  if [ ! -f "$ENV_STAGE/.ready" ]; then
    echo "[$(date +%T)] extracting env to $ENV_STAGE ..."
    tar xzf ~/envs/afnet_env3.tar.gz -C "$ENV_STAGE"; touch "$ENV_STAGE/.ready"
  fi
) 9>/tmp/afnet_env3.lock
export PYTHONPATH="$ENV_STAGE/afnet_env/lib/python3.10/site-packages"
source "${SLURM_SUBMIT_DIR:-$HOME/projects/ward/code}/hpc/env_guard.sh"

source "${SLURM_SUBMIT_DIR:-$HOME/projects/ward/code}/hpc/scratch_common.sh"

SRC="$HOME/data/ajile12_cache"
[ -d "$SRC" ] || { echo "MISSING PREREQUISITE: $SRC" >&2
                   echo "  fix: sbatch hpc/ward_ajile_prep.slurm and wait for it to finish" >&2
                   exit 1; }
export AJILE_CACHE="$SCRATCH/ajile12_cache"
mkdir -p "$AJILE_CACHE"
cp "$SRC"/* "$AJILE_CACHE/"

cd ~/projects/ward/code
export PYTHONPATH="$PWD:$PYTHONPATH"
echo "[$(date +%T)] node $(hostname)  cond=$COND  cache=$(du -sh "$AJILE_CACHE" | cut -f1)"
/usr/bin/python3 -c "import torch; print('torch', torch.__version__, 'cuda?', torch.cuda.is_available())"
/usr/bin/python3 -u -m experiments.run_ajile_transfer "$COND"
echo "[$(date +%T)] DONE"
