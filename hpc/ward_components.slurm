#!/bin/bash
#SBATCH --job-name=ward-components
#SBATCH --partition=main-cpu
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=04:00:00
#SBATCH --output=/home/faesayl/projects/ward/logs/%x_%j.out
#SBATCH --exclude=ctit088
# ctit088 is Ubuntu 24.04 with python3.12; the packed envs are built for python3.10, so
# every extension module fails to load there (verified 2026-08-18). hpc/env_guard.sh catches
# the same mismatch on any other node that drifts.
# Reviewer 1.7 / 2.3: cross-subject component homology (retrieval, silhouette, ARI, MNI centroids)
# against the permuted-label null. No training, so no GPU.
source "${SLURM_SUBMIT_DIR:-$HOME/projects/ward/code}/hpc/scratch.sh"
/usr/bin/python3 -u -m experiments.run_component_metrics
echo "[$(date +%T)] DONE"
