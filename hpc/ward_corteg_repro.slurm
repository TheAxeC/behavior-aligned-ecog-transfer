#!/bin/bash
#SBATCH --job-name=ward-corteg-repro
#SBATCH --partition=main-gpu
#SBATCH --exclude=ctit088
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=20:00:00
#SBATCH --output=/home/faesayl/projects/ward/logs/%x_%j.out
# REPRODUCTION CONTROL for reviewer 1.3, and a gate on the head-to-head.
#
# The matched-split comparison put CORTEG at 0.183 against their published 0.554. A gap that size
# against a method's own reported number usually means the harness is wrong, not that the method
# collapsed, so nothing from that comparison is reportable until this job says otherwise. Here their
# code runs on OUR rebuild of the data but under THEIR split (first 400 s train, rest test) and
# THEIR pooled protocol. If the mean lands near 0.554 the pipeline is sound and the matched-split
# drop is a real protocol effect. If it lands near 0.183 again, the fault is ours and the
# head-to-head is void.
set -e
ENV_STAGE=/local/$USER/corteg
mkdir -p "$ENV_STAGE"
( flock 9
  if [ ! -f "$ENV_STAGE/.ready" ]; then
    tar xzf ~/envs/corteg_env.tar.gz -C "$ENV_STAGE"; touch "$ENV_STAGE/.ready"
  fi
) 9>/tmp/corteg_env.lock
export PYTHONPATH="$ENV_STAGE/corteg_env/lib/python3.10/site-packages"
source "${SLURM_SUBMIT_DIR:-$HOME/projects/ward/code}/hpc/env_guard.sh"

source "${SLURM_SUBMIT_DIR:-$HOME/projects/ward/code}/hpc/scratch_common.sh"

export PYTHONIOENCODING=utf-8
export LC_ALL=C.UTF-8
export LANG=C.UTF-8

export WARD_DATA="$SCRATCH/stanford_fingerflex"
mkdir -p "$WARD_DATA"; cp -r ~/data/stanford_fingerflex/*/ "$WARD_DATA/"
export CORTEG_REPO="$HOME/projects/ward/external/CORTEG"

# --- rebuild the windows under THEIR split ---------------------------------------------------
export CORTEG_SPLIT=theirs
DATA="$SCRATCH/corteg_theirsplit"
cd ~/projects/ward/code
export PYTHONPATH="$PWD:$PYTHONPATH"
echo "[$(date +%T)] node $(hostname)  building CORTEG windows under THEIR split"
/usr/bin/python3 -u -m experiments.run_corteg_prep "$DATA"

# --- their pooled protocol, their hyperparameters, all nine subjects --------------------------
export CORTEG_DATA_ROOT="$DATA"; export ECOG_DATA_ROOT="$DATA"
export ECOG_PRETRAINED_ROOT="$HOME/models/corteg"
OUT="$SCRATCH/out"; mkdir -p "$OUT"
REPO="$HOME/projects/ward/external/CORTEG"
cd "$REPO"; export PYTHONPATH="$REPO:$PYTHONPATH"
nvidia-smi --query-gpu=name --format=csv,noheader | head -1

/usr/bin/python3 -u -m experiments.run_regression_hilo_clean \
    --dataset Stanford --train_mode pooled \
    --data_root "$DATA" --val_ratio 0.1 \
    --steegformer_variant small \
    --epochs 100 --early_stop_patience 90 --batch_size 64 --lr 3e-3 --weight_decay 0.01 \
    --sched cosine --warmup_epochs 10 --min_lr 1e-5 --use_amp \
    --lora_last_n 4 --lora_r 4 --lora_alpha 16 --lora_dropout 0.2 \
    --lora_targets "qkv,proj,fc1,fc2" \
    --channel_adapter knn_soft_fourier --knn_k 8 \
    --use_ecog_fuser --hi_patch_size 25 --hi_inject_last_n 4 \
    --merge_strategy average --stream both --xyz_mode real --adapter_branch both \
    --seed 42 --save_root "$OUT"

DEST="$HOME/projects/ward/results/corteg_repro"
mkdir -p "$DEST"; cp -r "$OUT/." "$DEST/" 2>/dev/null || true
echo "[$(date +%T)] target for this control: CORTEG's published Stanford pooled mean r = 0.554"
echo "[$(date +%T)] DONE"
