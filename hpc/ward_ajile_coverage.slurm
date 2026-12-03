#!/bin/bash
#SBATCH --job-name=ward-ajile-coverage
#SBATCH --partition=main-cpu
#SBATCH --exclude=ctit088
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=03:00:00
#SBATCH --output=/home/faesayl/projects/ward/logs/%x_%j.out
# Reviewer 2.3: functional coverage of hand and arm motor cortex across the AJILE12 cohort.
# Reads slices of the session files in place rather than staging them: each job touches a few
# percent of 160 GB, so copying would add NFS traffic instead of removing it (howto section 2a).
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

export AJILE_RAW="$HOME/data/ajile12"
cd ~/projects/ward/code
export PYTHONPATH="$PWD:$PYTHONPATH"
echo "[$(date +%T)] node $(hostname)  scratch=$SCRATCH"
/usr/bin/python3 -u -m experiments.run_ajile_coverage
echo "[$(date +%T)] DONE"
