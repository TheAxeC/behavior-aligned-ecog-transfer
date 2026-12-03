#!/bin/bash
#SBATCH --job-name=ward-calib-curve
#SBATCH --partition=main-gpu
#SBATCH --exclude=ctit088
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=08:00:00
#SBATCH --output=/home/faesayl/projects/ward/logs/%x_%j.out
# Calibration-amount curve: cross-subject correlation against minutes of target calibration data.
#
# All job I/O goes through hpc/scratch.sh: the env is staged once per node, the interpreter is
# checked against it, /local/$SLURM_JOB_ID is created with a cleanup trap, the recordings are staged
# onto node-local NVMe, and results are written there and copied back to home on exit. Nothing in
# this job writes to NFS home while it runs. Required by the HPC admins; see
# docs/HPC-UTwente-howto.md section 2a.
source "${SLURM_SUBMIT_DIR:-$HOME/projects/ward/code}/hpc/scratch.sh"
/usr/bin/python3 -c "import torch; print('torch', torch.__version__, 'cuda?', torch.cuda.is_available())"
/usr/bin/python3 -u -m experiments.run_calib_curve
echo "[$(date +%T)] DONE"
