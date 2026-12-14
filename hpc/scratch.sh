# Job prelude of the ward SLURM jobs on the Stanford recordings with the afnet_env3 env. Source it as
# the first thing the job does; the job must be submitted from the code folder:
#
#   source "$SLURM_SUBMIT_DIR/hpc/scratch.sh" || exit 1
#
# A job script does not repeat the env staging or the scratch handling itself; it sources this file. Job output
# written to the shared home file system strains its storage server; see docs/HPC-UTwente-howto.md
# section 2a.
#
# What it does, in the order the cluster requires:
#   1. stages the packed env once per node to $SCRATCH_ROOT/$USER/ward-bttr-crosssubject and sets PY
#      to the Python it carries (hpc/env_stage.sh), checking that Python against the env
#      (hpc/env_guard.sh).
#   2. creates $SCRATCH_ROOT/$USER/$SLURM_JOB_ID, points TMPDIR at it, and registers a cleanup trap
#      (hpc/scratch_common.sh). SLURM does not create or remove this folder: the prolog only drops
#      caches and the epilog is a bare `exit 0`, so without the trap the folder stays on the node.
#   3. stages the Stanford recordings onto that node-local folder and points WARD_DATA at them.
#   4. points WARD_RESULTS at node-local scratch, so the run writes there instead of home, and
#      copies the results to the code folder's results/ on exit. The copy runs from the trap, so
#      results survive a timeout or a cancellation as well as a clean finish.
set -e
WARD_CODE="$SLURM_SUBMIT_DIR"

# --- 1. env (node-local software cache, not per-job) -----------------------------------------
source "$WARD_CODE/hpc/env_stage.sh" afnet_env3

# --- 2. per-job scratch, TMPDIR, results staging, and mandatory cleanup ---------------------
source "$WARD_CODE/hpc/scratch_common.sh"

# --- 3. stage the data (small, read end to end, so worth copying) ---------------------------
export WARD_DATA="$SCRATCH/stanford_fingerflex"
mkdir -p "$WARD_DATA"
cp -r ~/data/stanford_fingerflex/*/ "$WARD_DATA/"
echo "[$(date +%T)] node $(hostname)  scratch=$SCRATCH  data=$(du -sh "$WARD_DATA" | cut -f1)"

cd "$WARD_CODE"
export PYTHONPATH="$PWD:$PYTHONPATH"
