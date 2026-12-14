#!/bin/bash
#SBATCH --job-name=ward-tcn-loso
#SBATCH --partition=main-gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=10:00:00
#SBATCH --array=0-3
#SBATCH --output=logs/%x_%A_%a.out
# TCN seq2seq decoder on the shared finger-aligned component space, leave-one-subject-out sweep.
# One array task per config in run_loso_tcn.GRID; config 2 is the headline Table 2 number.
#
# All job I/O goes through hpc/scratch.sh: the env is staged once per node and its Python checked
# against it, a per-job node-local scratch folder is created with a cleanup trap, the recordings are
# staged there, and results are written there and copied back to the code folder's results/ on exit.
# Nothing in this job writes to the shared home file system while it runs. Required by the HPC
# admins; see docs/HPC-UTwente-howto.md section 2a.
source "$SLURM_SUBMIT_DIR/hpc/scratch.sh" || exit 1
"$PY" -c "import torch; print('torch', torch.__version__, 'cuda?', torch.cuda.is_available())"
"$PY" -u -m experiments.run_loso_tcn "$SLURM_ARRAY_TASK_ID"
echo "[$(date +%T)] DONE"
