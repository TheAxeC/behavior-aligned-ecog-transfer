#!/bin/bash
#SBATCH --job-name=ward-components
#SBATCH --partition=main-cpu
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=04:00:00
#SBATCH --output=logs/%x_%j.out
# Reviewer 1.7 / 2.3: cross-subject component homology (retrieval, silhouette, ARI, MNI centroids)
# against the permuted-label null. No training, so no GPU.
source "$SLURM_SUBMIT_DIR/hpc/scratch.sh" || exit 1
"$PY" -u -m experiments.run_component_metrics
echo "[$(date +%T)] DONE"
