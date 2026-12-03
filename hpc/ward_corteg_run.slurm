#!/bin/bash
#SBATCH --job-name=ward-corteg-run
#SBATCH --partition=main-gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=24:00:00
#SBATCH --array=0-6
#SBATCH --output=/home/faesayl/projects/ward/logs/%x_%A_%a.out
#SBATCH --exclude=ctit088
# ctit088 is Ubuntu 24.04 with python3.12; the packed envs are built for python3.10, so
# every extension module fails to load there (verified 2026-08-18). hpc/env_guard.sh catches
# the same mismatch on any other node that drifts.
# Reviewer 1.3, stage 2: CORTEG's own two-stage leave-one-subject-out protocol, run on OUR split.
# One array task per held-out subject: stage 1 pools the other subjects, stage 2 calibrates on the
# held-out one. Their code, their hyperparameters, their checkpoint; only the split is ours.
#
# Array index maps to the paper's seven subjects. Extend to 0-8 for the full nine-subject library.
set -e
SUBJECTS=(bp zt jp ht mv wc jc)
HELDOUT=${SUBJECTS[$SLURM_ARRAY_TASK_ID]}

ENV_STAGE=/local/$USER/corteg
mkdir -p "$ENV_STAGE"
( flock 9
  if [ ! -f "$ENV_STAGE/.ready" ]; then
    echo "[$(date +%T)] extracting corteg env to $ENV_STAGE ..."
    tar xzf ~/envs/corteg_env.tar.gz -C "$ENV_STAGE"
    touch "$ENV_STAGE/.ready"
  fi
) 9>/tmp/corteg_env.lock
export PYTHONPATH="$ENV_STAGE/corteg_env/lib/python3.10/site-packages"
source "${SLURM_SUBMIT_DIR:-$HOME/projects/ward/code}/hpc/env_guard.sh"

source "${SLURM_SUBMIT_DIR:-$HOME/projects/ward/code}/hpc/scratch_common.sh"

# stage the prepared windows onto node-local NVMe: they are large and read end to end every epoch
SRC="$HOME/data/corteg_stanford_ourprotocol"
[ -d "$SRC" ] || { echo "MISSING PREREQUISITE: $SRC" >&2
                   echo "  fix: sbatch hpc/ward_corteg_prep.slurm and wait for it to finish" >&2
                   exit 1; }
export CORTEG_DATA_ROOT="$SCRATCH/corteg_data"
export ECOG_DATA_ROOT="$CORTEG_DATA_ROOT"
mkdir -p "$CORTEG_DATA_ROOT"
cp "$SRC"/* "$CORTEG_DATA_ROOT/"

export ECOG_PRETRAINED_ROOT="$HOME/models/corteg"
OUT="$SCRATCH/out/$HELDOUT"
mkdir -p "$OUT"

# CORTEG's runner prints unicode arrows in its logging. Nodes differ in default stdout encoding
# (ctit085 gave latin-1), where those prints raise UnicodeEncodeError and kill the run minutes in.
# Force UTF-8 rather than patching their code.
export PYTHONIOENCODING=utf-8
export LC_ALL=C.UTF-8
export LANG=C.UTF-8
REPO="$HOME/projects/ward/external/CORTEG"
cd "$REPO"
export PYTHONPATH="$REPO:$PYTHONPATH"
echo "[$(date +%T)] node $(hostname)  held-out=$HELDOUT  scratch=$SCRATCH"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || true
/usr/bin/python3 -c "import torch; print('torch', torch.__version__, 'cuda?', torch.cuda.is_available())"

# The validation ratio their tail split needs so that their validation window IS ours (15 of the
# first 80 percent of each recording). run_corteg_prep prints the realised per-subject values.
VAL_RATIO=$(/usr/bin/python3 -c "
import json, statistics
m = json.load(open('$CORTEG_DATA_ROOT/split_manifest.json'))['subjects']
print(round(statistics.fmean([s['val_ratio'] for s in m]), 6))")
echo "[$(date +%T)] val_ratio=$VAL_RATIO"

# --- Stage 1: pool every subject except the held-out one -----------------------------------
/usr/bin/python3 -u -m experiments.run_regression_hilo_clean \
    --dataset Stanford --train_mode pooled --exclude_subjects "$HELDOUT" \
    --data_root "$CORTEG_DATA_ROOT" --val_ratio "$VAL_RATIO" \
    --steegformer_variant small \
    --epochs 100 --early_stop_patience 90 --batch_size 64 --lr 3e-3 --weight_decay 0.01 \
    --sched cosine --warmup_epochs 10 --min_lr 1e-5 --use_amp \
    --lora_last_n 4 --lora_r 4 --lora_alpha 16 --lora_dropout 0.2 \
    --lora_targets "qkv,proj,fc1,fc2" \
    --channel_adapter knn_soft_fourier --knn_k 8 \
    --use_ecog_fuser --hi_patch_size 25 --hi_inject_last_n 4 \
    --merge_strategy average --stream both --xyz_mode real --adapter_branch both \
    --seed 42 --save_root "$OUT/stage1" --save_ckpt_path "$OUT/stage1/checkpoint.pth"

# --- Stage 2: calibrate on the held-out subject ---------------------------------------------
/usr/bin/python3 -u -m experiments.run_regression_hilo_clean \
    --dataset Stanford --train_mode per_subject --finetune_subjects "$HELDOUT" \
    --finetune_from "$OUT/stage1/checkpoint.pth" \
    --finetune_modules "head,lora,adapter" \
    --finetune_lr_lora 3e-3 --finetune_lr_adapter 3e-2 \
    --data_root "$CORTEG_DATA_ROOT" --val_ratio "$VAL_RATIO" \
    --epochs 30 --early_stop_patience 30 --batch_size 64 --weight_decay 0.01 \
    --sched cosine --warmup_epochs 2 --min_lr 1e-5 --use_amp \
    --lora_last_n 4 --lora_r 4 --lora_alpha 16 --lora_targets "qkv,proj,fc1,fc2" \
    --channel_adapter knn_soft_fourier --knn_k 8 \
    --use_ecog_fuser --hi_patch_size 25 --hi_inject_last_n 4 \
    --merge_strategy average --stream both --xyz_mode real --adapter_branch both \
    --seed 42 --save_root "$OUT/stage2"

DEST="$HOME/projects/ward/results/corteg/$HELDOUT"
mkdir -p "$DEST"
cp -r "$OUT/stage2/." "$DEST/"
[ -f "$OUT/stage1/results_pooled.json" ] && cp "$OUT/stage1/results_pooled.json" "$DEST/stage1_results_pooled.json"
echo "[$(date +%T)] results copied to $DEST"
echo "[$(date +%T)] DONE"
