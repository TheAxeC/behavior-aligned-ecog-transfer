#!/bin/bash
#SBATCH --job-name=ward-baselines
#SBATCH --partition=main-gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=80G
#SBATCH --time=16:00:00
#SBATCH --output=logs/%x_%j.out
# Same-protocol baselines: behaviour-supervised alignment against first-43 with no alignment and
# first-43 with Euclidean Alignment. Table 3.
#
# All job I/O goes through hpc/scratch.sh: the env is staged once per node and its Python checked
# against it, a per-job node-local scratch folder is created with a cleanup trap, the recordings are
# staged there, and results are written there and copied back to the code folder's results/ on exit.
# Nothing in this job writes to the shared home file system while it runs. Required by the HPC
# admins; see docs/HPC-UTwente-howto.md section 2a.
source "$SLURM_SUBMIT_DIR/hpc/scratch.sh" || exit 1
"$PY" -c "import torch; print('torch', torch.__version__, 'cuda?', torch.cuda.is_available())"
"$PY" -u -m experiments.run_baselines
echo "[$(date +%T)] DONE"
