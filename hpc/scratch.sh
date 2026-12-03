# Mandatory job prelude for EVERY ward SLURM script. Source it as the first thing the job does:
#
#   source "${SLURM_SUBMIT_DIR:-$HOME/projects/ward/code}/hpc/scratch.sh"
#
# Do not hand-roll the env staging or the scratch handling in an individual job script. Writing job
# output to NFS home is what put the shared storage server under strain and produced two direct
# requests from the HPC admins (2026-07-15 and 2026-07-30); see docs/HPC-UTwente-howto.md section 2a.
#
# What it does, in the order the cluster requires:
#   1. stages the packed venv ONCE PER NODE to /local/$USER/afnet3, flock-guarded behind a .ready
#      marker and reused across jobs. It is a software cache, not intermediate data: re-extracting
#      3 GB per job would ADD NFS load rather than remove it.
#   2. checks the node's system interpreter matches the packed env, because the cluster runs a mix
#      of Ubuntu 22.04 with python3.10 and 24.04 with python3.12.
#   3. creates /local/$SLURM_JOB_ID, points TMPDIR at it, and registers a cleanup trap. SLURM does
#      not create or remove this directory: the prolog only drops caches and the epilog is a bare
#      `exit 0`, so without the trap every node keeps our litter.
#   4. stages the Stanford recordings onto that node-local NVMe and points WARD_DATA at them.
#   5. points WARD_RESULTS at node-local scratch, so the run writes there instead of home, and
#      copies the results back to home on exit. The copy runs from the trap, so results survive a
#      timeout or a cancellation as well as a clean finish.
set -e

# --- 1. env (node-local software cache, NOT per-job) ---------------------------------------
ENV_STAGE=/local/$USER/afnet3
mkdir -p "$ENV_STAGE"
( flock 9
  if [ ! -f "$ENV_STAGE/.ready" ]; then
    echo "[$(date +%T)] extracting env to $ENV_STAGE ..."
    tar xzf ~/envs/afnet_env3.tar.gz -C "$ENV_STAGE"
    touch "$ENV_STAGE/.ready"
  fi
) 9>/tmp/afnet_env3.lock
export PYTHONPATH="$ENV_STAGE/afnet_env/lib/python3.10/site-packages"

# --- 2. interpreter guard (this cluster is NOT homogeneous) ---------------------------------
source "${SLURM_SUBMIT_DIR:-$HOME/projects/ward/code}/hpc/env_guard.sh"

# --- 3. per-job scratch, TMPDIR, results staging, and mandatory cleanup ---------------------
source "${SLURM_SUBMIT_DIR:-$HOME/projects/ward/code}/hpc/scratch_common.sh"

# --- 4. stage the data (small, read end to end -> worth copying) ----------------------------
export WARD_DATA="$SCRATCH/stanford_fingerflex"
mkdir -p "$WARD_DATA"
cp -r ~/data/stanford_fingerflex/*/ "$WARD_DATA/"
echo "[$(date +%T)] node $(hostname)  scratch=$SCRATCH  data=$(du -sh "$WARD_DATA" | cut -f1)"

cd ~/projects/ward/code
export PYTHONPATH="$PWD:$PYTHONPATH"
