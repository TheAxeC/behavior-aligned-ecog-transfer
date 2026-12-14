#!/bin/bash
#SBATCH --job-name=ward-miller-track
#SBATCH --partition=main-gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=80G
#SBATCH --time=12:00:00
#SBATCH --output=logs/%x_%A_%a.out
# Reviewers 1.2 and 3.1 on the Miller cursor-tracking cohort. Array index selects task and mode:
#   0 mouse within      1 joystick within      <- the GATE, run and read these first
#   2 mouse aligned     3 joystick aligned
#   4 mouse firstk      5 joystick firstk
set -e
COMBOS=("mouse within" "joystick within" "mouse aligned" "joystick aligned" "mouse firstk" "joystick firstk")
set -- ${COMBOS[$SLURM_ARRAY_TASK_ID]}
TASK=$1; MODE=$2

WARD_CODE="$SLURM_SUBMIT_DIR"
source "$WARD_CODE/hpc/env_stage.sh" afnet_env3
source "$WARD_CODE/hpc/scratch_common.sh"

# the archives are ~340 MB in total and are read end to end, so staging them is worth it
export MILLER_RAW="$SCRATCH/miller"
export MILLER_CACHE="$SCRATCH/miller/unpacked"
mkdir -p "$MILLER_RAW"
cp ~/data/miller-ecog-library/*.zip "$MILLER_RAW/"

cd "$WARD_CODE"
export PYTHONPATH="$PWD:$PYTHONPATH"
echo "[$(date +%T)] node $(hostname)  task=$TASK mode=$MODE"
"$PY" -c "import torch; print('torch', torch.__version__, 'cuda?', torch.cuda.is_available())"
"$PY" -u -m experiments.run_miller_track "$TASK" "$MODE"
echo "[$(date +%T)] DONE"
