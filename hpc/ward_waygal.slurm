#!/bin/bash
#SBATCH --job-name=ward-waygal
#SBATCH --partition=main-gpu
#SBATCH --exclude=ctit088
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=16:00:00
#SBATCH --output=/home/faesayl/projects/ward/logs/%x_%A_%a.out
# Reviewers 1.2 and 3.1 on the WAY-EEG-GAL cohort. Mode comes from the array index:
#   0 = within-subject ceiling (the GATE; a transfer number means nothing until this works)
#   1 = leave-one-participant-out with behaviour-supervised alignment
#   2 = the same with correspondence destroyed by a per-participant channel permutation
#   3 = the trial-mean floor, which is what makes 0, 1 and 2 interpretable: these trials are
#       cue-locked and stereotyped, so part of the trajectory is predictable with no neural data.
# Submit 0 and 3 first, read them together, and only then release 1 and 2.
set -e
MODES=(within aligned permuted trialmean)
MODE=${MODES[$SLURM_ARRAY_TASK_ID]}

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

SRC="$HOME/data/way-eeg-gal_cache"
[ -d "$SRC" ] || { echo "MISSING PREREQUISITE: $SRC" >&2
                   echo "  fix: sbatch hpc/ward_waygal_prep.slurm and wait for it" >&2; exit 1; }
export WAYGAL_CACHE="$SCRATCH/way-eeg-gal_cache"
mkdir -p "$WAYGAL_CACHE"; cp "$SRC"/* "$WAYGAL_CACHE/"

cd ~/projects/ward/code
export PYTHONPATH="$PWD:$PYTHONPATH"
echo "[$(date +%T)] node $(hostname)  mode=$MODE  cache=$(du -sh "$WAYGAL_CACHE" | cut -f1)"
/usr/bin/python3 -c "import torch; print('torch', torch.__version__, 'cuda?', torch.cuda.is_available())"
/usr/bin/python3 -u -m experiments.run_waygal "$MODE"
echo "[$(date +%T)] DONE"
