#!/bin/bash
# One command to reproduce every WARD table on the UTwente HPC, original submission and revision.
#
#   bash hpc/run_all.sh              # submit everything
#   bash hpc/run_all.sh submission   # only the eight original-submission jobs
#   bash hpc/run_all.sh revision     # only the revision jobs
#
# Every job routes its I/O through hpc/scratch.sh or hpc/scratch_common.sh: the env is staged once
# per node, the node's interpreter is checked against it, /local/$SLURM_JOB_ID is created with a
# cleanup trap, inputs are staged onto node-local NVMe, and results are written there and copied
# back to home on exit. No job writes to NFS home while it runs. This is a standing requirement from
# the HPC admins, not a preference; see docs/HPC-UTwente-howto.md section 2a.
#
# The jobs are INDEPENDENT except where a dependency is set below. This script submits and exits in
# seconds; you can log out. When the jobs finish, draw the figures locally with `python paper.py`.
#
# PREREQUISITES, checked loudly here and never silently mid-run:
#   - env tarballs  ~/envs/afnet_env3.tar.gz  and (revision only) ~/envs/corteg_env.tar.gz
#   - code synced to  ~/projects/ward/code    (re-rsync after any edit, then re-submit)
#   - Stanford data  ~/data/stanford_fingerflex/<c>/<c>_fingerflex.mat   (PURL zk881ps0522)
#   - revision only: ~/models/corteg/experiment3_small/checkpoint-300.pth (ST-EEGFormer release),
#     the CORTEG clone at ~/projects/ward/external/CORTEG, ~/data/ajile12 (dandiset 000055) and
#     ~/data/way-eeg-gal (figshare collection 988376)
set -e
WHAT="${1:-all}"

fail(){ echo "[run_all] MISSING PREREQUISITE: $1" >&2; echo "  fix: $2" >&2; exit 1; }
[ -f "$HOME/envs/afnet_env3.tar.gz" ] || fail "packed env ~/envs/afnet_env3.tar.gz" \
  "build the venv from requirements.txt on a login node (--no-cache-dir) and pack it there (README, Reproduce)"
ls "$HOME/data/stanford_fingerflex"/*/*_fingerflex.mat >/dev/null 2>&1 || \
  fail "Stanford fingerflex .mat under ~/data/stanford_fingerflex/<subj>/" \
  "download fingerflex.zip from the Stanford Digital Repository PURL zk881ps0522 (CC BY-SA) and extract per subject"

if [ "$WHAT" != "submission" ]; then
  [ -f "$HOME/envs/corteg_env.tar.gz" ] || fail "packed env ~/envs/corteg_env.tar.gz" \
    "build it on a login node from CORTEG's requirements plus mne, and pack it there (README, Reproduce)"
  [ -f "$HOME/models/corteg/experiment3_small/checkpoint-300.pth" ] || \
    fail "ST-EEGFormer backbone ~/models/corteg/experiment3_small/checkpoint-300.pth" \
    "download it from the ST-EEGFormer GitHub release ST-EEGFormer-small"
  [ -d "$HOME/projects/ward/external/CORTEG" ] || fail "CORTEG clone" \
    "git clone https://github.com/LiuyinYang1101/CORTEG.git ~/projects/ward/external/CORTEG"
  ls "$HOME/data/ajile12"/*.nwb >/dev/null 2>&1 || fail "AJILE12 sessions under ~/data/ajile12" \
    "fetch one session per subject from DANDI dandiset 000055 (see README, Data)"
  ls "$HOME/data/way-eeg-gal"/P*.zip >/dev/null 2>&1 || fail "WAY-EEG-GAL archives under ~/data/way-eeg-gal" \
    "fetch the 12 participant archives from figshare collection 988376 (see README, Data)"
fi

mkdir -p "$HOME/projects/ward/logs"
cd "$(dirname "$0")/.."
sb(){ printf '%-30s = %s\n' "$1" "$(sbatch --parsable "hpc/$1")"; }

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
  sb ward_components.slurm       #             cross-subject component homology
  sb ward_ajile_coverage.slurm   #             AJILE12 motor coverage (reviewer 2.3)

  echo "== revision: reviewer 1.3, CORTEG head to head =="
  PREP=$(sbatch --parsable hpc/ward_corteg_prep.slurm)
  printf '%-30s = %s\n' "ward_corteg_prep.slurm" "$PREP"
  RUN=$(sbatch --parsable --dependency=afterok:"$PREP" hpc/ward_corteg_run.slurm)
  printf '%-30s = %s\n' "ward_corteg_run.slurm" "$RUN"
  printf '%-30s = %s\n' "ward_corteg_score.slurm" \
    "$(sbatch --parsable --dependency=afterok:"$RUN" hpc/ward_corteg_score.slurm)"
  # the reproduction control gates the head-to-head: it must recover CORTEG's published 0.554
  sb ward_corteg_repro.slurm

  echo "== revision: reviewer 1.2 and 3.1, second cohort =="
  WPREP=$(sbatch --parsable hpc/ward_waygal_prep.slurm)
  printf '%-30s = %s\n' "ward_waygal_prep.slurm" "$WPREP"
  printf '%-30s = %s\n' "ward_waygal.slurm (0-2)" \
    "$(sbatch --parsable --dependency=afterok:"$WPREP" --array=0-2 hpc/ward_waygal.slurm)"
fi

echo
echo "watch: squeue -u $USER ; logs: ~/projects/ward/logs/ ; you can log out."
echo "when they finish, draw the figures locally (no GPU):  python paper.py   # -> results/interp/"
