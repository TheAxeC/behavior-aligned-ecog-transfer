#!/bin/bash
# One command to reproduce every WARD table on a SLURM cluster, original submission and revision.
# Run it on the cluster login node, from anywhere; it submits every job from the code folder:
#
#   bash hpc/run_all.sh              # submit everything
#   bash hpc/run_all.sh submission   # only the eight original-submission jobs
#   bash hpc/run_all.sh revision     # only the revision jobs
#
# Every job routes its I/O through hpc/scratch.sh or hpc/scratch_common.sh: the env is staged once
# per node and its Python checked against it, a per-job folder on node-local disk is created with a
# cleanup trap, inputs are staged onto that disk, and results are written there and copied back to
# the code folder on exit. No job writes to the shared home file system while it runs. This is a
# standing requirement from the HPC admins; see docs/HPC-UTwente-howto.md section 2a.
#
# The cluster settings (partitions, GPU request, excluded nodes, QOS, node-local disk, Python) are the
# variables of hpc/cluster.sh; on another cluster set the ones that differ, e.g.
#   GPU_PARTITION=gpu CPU_PARTITION=cpu GPU_EXCLUDE= SCRATCH_ROOT=/scratch bash hpc/run_all.sh
# (code/README.md, "Running on another cluster").
#
# The jobs are independent except where a dependency is set below. This script submits and exits in
# seconds; you can log out. When the jobs finish, draw the figures locally with `python paper.py`.
#
# PREREQUISITES, checked loudly here and never silently mid-run:
#   - env tarballs  ~/envs/afnet_env3.tar.gz  and (revision only) ~/envs/corteg_env.tar.gz,
#     built by hpc/env_build.sh
#   - Stanford data  ~/data/stanford_fingerflex/<c>/<c>_fingerflex.mat   (PURL zk881ps0522)
#   - revision only: ~/models/corteg/experiment3_small/checkpoint-300.pth (ST-EEGFormer release),
#     the CORTEG clone at external/CORTEG beside code/ (or the folder CORTEG_REPO names),
#     ~/data/ajile12 (dandiset 000055), ~/data/way-eeg-gal (figshare collection 988376) and the cursor-tracking
#     archives mouse_track.zip and joystick_track.zip in ~/data/miller-ecog-library (PURL zk881ps0522)
set -e
WHAT="${1:-all}"
CODE="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
CORTEG_REPO="${CORTEG_REPO:-$(cd "$CODE/.." && pwd)/external/CORTEG}"

fail(){ echo "[run_all] MISSING PREREQUISITE: $1" >&2; echo "  fix: $2" >&2; exit 1; }
[ -f "$HOME/envs/afnet_env3.tar.gz" ] || fail "packed env ~/envs/afnet_env3.tar.gz" \
  "build it on the login node, from code/: bash -l hpc/env_build.sh afnet_env3"
ls "$HOME/data/stanford_fingerflex"/*/*_fingerflex.mat >/dev/null 2>&1 || \
  fail "Stanford fingerflex .mat under ~/data/stanford_fingerflex/<subj>/" \
  "download fingerflex.zip from the Stanford Digital Repository PURL zk881ps0522 (CC BY-SA) and extract per subject"

if [ "$WHAT" != "submission" ]; then
  [ -f "$HOME/envs/corteg_env.tar.gz" ] || fail "packed env ~/envs/corteg_env.tar.gz" \
    "build it on the login node, from code/: bash -l hpc/env_build.sh corteg_env"
  [ -f "$HOME/models/corteg/experiment3_small/checkpoint-300.pth" ] || \
    fail "ST-EEGFormer backbone ~/models/corteg/experiment3_small/checkpoint-300.pth" \
    "download it from the ST-EEGFormer GitHub release ST-EEGFormer-small"
  [ -d "$CORTEG_REPO" ] || fail "CORTEG clone at $CORTEG_REPO" \
    "git clone https://github.com/LiuyinYang1101/CORTEG.git $CORTEG_REPO"
  ls "$HOME/data/ajile12"/*.nwb >/dev/null 2>&1 || fail "AJILE12 sessions under ~/data/ajile12" \
    "bash hpc/fetch_data.sh ajile12   (once, on a machine with internet)"
  ls "$HOME/data/way-eeg-gal"/P*.zip >/dev/null 2>&1 || fail "WAY-EEG-GAL archives under ~/data/way-eeg-gal" \
    "bash hpc/fetch_data.sh way-eeg-gal   (once, on a machine with internet)"
  for t in mouse_track joystick_track; do
    [ -f "$HOME/data/miller-ecog-library/$t.zip" ] || fail "cursor-tracking archive ~/data/miller-ecog-library/$t.zip" \
      "curl -fsSL -o ~/data/miller-ecog-library/$t.zip https://stacks.stanford.edu/file/druid:zk881ps0522/$t.zip"
  done
fi
export CORTEG_REPO

cd "$CODE"
mkdir -p logs
source hpc/cluster.sh

# The job scripts this run submits, by kind; cluster_check tries each with the cluster settings before the first job.
GPU_JOBS=() CPU_JOBS=()
if [ "$WHAT" = "all" ] || [ "$WHAT" = "submission" ]; then
  GPU_JOBS+=(ward_tcn ward_baselines ward_calib ward_anat_ablation ward_full9ens ward_permute ward_seed ward_donor)
fi
if [ "$WHAT" = "all" ] || [ "$WHAT" = "revision" ]; then
  GPU_JOBS+=(ward_hparam ward_learned_align ward_complexity ward_corteg_run ward_corteg_score ward_corteg_repro ward_waygal)
  GPU_JOBS+=(ward_their_split ward_miller_track)
  CPU_JOBS+=(ward_components ward_ajile_coverage ward_corteg_prep ward_waygal_prep)
fi
CHECKS=(gpu python)
[ ${#CPU_JOBS[@]} -gt 0 ] && CHECKS+=(cpu)
for j in "${GPU_JOBS[@]}"; do CHECKS+=("gpu:hpc/$j.slurm"); done
for j in ${CPU_JOBS[@]+"${CPU_JOBS[@]}"}; do CHECKS+=("cpu:hpc/$j.slurm"); done
cluster_check "${CHECKS[@]}"

# sb submits a GPU job script of hpc/, sbc a CPU one, each with the options of hpc/cluster.sh.
sb(){ printf '%-30s = %s\n' "$1" "$(sbatch --parsable "${GPU_SBATCH[@]}" "hpc/$1")"; }
sbc(){ printf '%-30s = %s\n' "$1" "$(sbatch --parsable ${CPU_SBATCH[@]+"${CPU_SBATCH[@]}"} "hpc/$1")"; }

if [ "$WHAT" = "all" ] || [ "$WHAT" = "submission" ]; then
  echo "== original submission: headline + main tables =="
  sb ward_tcn.slurm              # array 0-3: run_loso_tcn -> ward_tcn_loso_<0-3>.csv (config 2 = Table 2)
  sb ward_baselines.slurm        #            run_baselines -> ward_baselines.csv     (Table 3)
  sb ward_calib.slurm            #            run_calib_curve -> ward_calib_curve.csv
  sb ward_anat_ablation.slurm    #            run_anat_ablation -> ward_anat_ablation.csv
  echo "== original submission: robustness =="
  sb ward_full9ens.slurm         #            run_robustness full9ens  -> ward_full9ens.csv
  sb ward_permute.slurm          #            run_robustness permute   -> ward_permute.csv
  sb ward_seed.slurm             # array 0-11: run_robustness seedsweep -> ward_seed<NN>.csv
  sb ward_donor.slurm            # array 1,2,4,6: run_robustness donorbars -> ward_donorbars_k<N>.csv
fi

if [ "$WHAT" = "all" ] || [ "$WHAT" = "revision" ]; then
  echo
  echo "== revision: reviewer 1.4, 1.5, 1.6, 1.7, 2.2, 2.3 =="
  sb ward_hparam.slurm           # array 0-12: hyperparameter sensitivity -> ward_hparam_<N>.csv
  sb ward_learned_align.slurm    # array 0-3:  fixed/learned/nonlinear/random heads
  sb ward_complexity.slurm       #             parameters, FLOPs, latency, memory
  sbc ward_components.slurm      #             cross-subject component homology (CPU)
  sbc ward_ajile_coverage.slurm  #             AJILE12 motor coverage (reviewer 2.3, CPU)

  echo "== revision: reviewer 1.3, CORTEG head to head =="
  PREP=$(sbatch --parsable ${CPU_SBATCH[@]+"${CPU_SBATCH[@]}"} hpc/ward_corteg_prep.slurm)
  printf '%-30s = %s\n' "ward_corteg_prep.slurm" "$PREP"
  RUN=$(sbatch --parsable "${GPU_SBATCH[@]}" --dependency=afterok:"$PREP" hpc/ward_corteg_run.slurm)
  printf '%-30s = %s\n' "ward_corteg_run.slurm" "$RUN"
  printf '%-30s = %s\n' "ward_corteg_score.slurm" \
    "$(sbatch --parsable "${GPU_SBATCH[@]}" --dependency=afterok:"$RUN" hpc/ward_corteg_score.slurm)"
  # the reproduction control gates the head-to-head: it must recover CORTEG's published 0.554
  sb ward_corteg_repro.slurm
  sb ward_their_split.slurm      #             our decoder under CORTEG's protocol -> ward_their_split.csv (Table tab:external)

  echo "== revision: reviewer 1.2 and 3.1, second cohort =="
  WPREP=$(sbatch --parsable ${CPU_SBATCH[@]+"${CPU_SBATCH[@]}"} hpc/ward_waygal_prep.slurm)
  printf '%-30s = %s\n' "ward_waygal_prep.slurm" "$WPREP"
  printf '%-30s = %s\n' "ward_waygal.slurm (0-2)" \
    "$(sbatch --parsable "${GPU_SBATCH[@]}" --dependency=afterok:"$WPREP" --array=0-2 hpc/ward_waygal.slurm)"
  # cursor-tracking cohort: the two within-subject gates (0, 1) and the joystick aligned and first-k arms (3, 5)
  printf '%-30s = %s\n' "ward_miller_track.slurm (0,1,3,5)" \
    "$(sbatch --parsable "${GPU_SBATCH[@]}" --array=0,1,3,5 hpc/ward_miller_track.slurm)"   # -> ward_miller_*.csv (Table tab:miller)
fi

echo
echo "watch: squeue -u $USER ; logs: $CODE/logs/ ; you can log out."
echo "when they finish, draw the figures locally (no GPU):  python paper.py   # -> results/interp/"
