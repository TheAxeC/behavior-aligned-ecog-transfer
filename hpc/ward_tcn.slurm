#!/bin/bash
#SBATCH --job-name=ward-tcn-loso
#SBATCH --partition=main-gpu
#SBATCH --exclude=ctit088
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=10:00:00
#SBATCH --array=0-3
#SBATCH --output=/home/faesayl/projects/ward/logs/%x_%A_%a.out
# TCN seq2seq decoder on the shared finger-aligned component space, leave-one-subject-out sweep.
# One array task per config in run_loso_tcn.GRID; config 2 is the headline Table 2 number.
#
# All job I/O goes through hpc/scratch.sh: the env is staged once per node, the interpreter is
# checked against it, /local/$SLURM_JOB_ID is created with a cleanup trap, the recordings are staged
# onto node-local NVMe, and results are written there and copied back to home on exit. Nothing in
# this job writes to NFS home while it runs. Required by the HPC admins; see
# docs/HPC-UTwente-howto.md section 2a.
source "${SLURM_SUBMIT_DIR:-$HOME/projects/ward/code}/hpc/scratch.sh"
/usr/bin/python3 -c "import torch; print('torch', torch.__version__, 'cuda?', torch.cuda.is_available())"
/usr/bin/python3 -u -m experiments.run_loso_tcn "$SLURM_ARRAY_TASK_ID"
echo "[$(date +%T)] DONE"
