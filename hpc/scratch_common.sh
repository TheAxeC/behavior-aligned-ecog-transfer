# Per-job scratch handling, shared by EVERY ward SLURM script regardless of which env it uses.
# Source it AFTER the job has staged its env and set PYTHONPATH.
#
#   source "${SLURM_SUBMIT_DIR:-$HOME/projects/ward/code}/hpc/scratch_common.sh"
#
# It creates /local/$SLURM_JOB_ID, points TMPDIR and WARD_RESULTS at it, and registers a trap that
# copies results back to home and then removes the directory. SLURM does not create or remove this
# directory: the prolog only drops caches and the epilog is a bare `exit 0`. Writing job output to
# NFS home is what strained the shared storage server and drew two direct requests from the HPC
# admins (2026-07-15, 2026-07-30); see docs/HPC-UTwente-howto.md section 2a.
export SCRATCH="/local/${SLURM_JOB_ID}"
export WARD_RESULTS="$SCRATCH/results"
WARD_RESULTS_HOME="${WARD_RESULTS_HOME:-$HOME/projects/ward/code/results}"

stage_out_results() {
  if [ -d "$WARD_RESULTS" ] && [ -n "$(ls -A "$WARD_RESULTS" 2>/dev/null)" ]; then
    mkdir -p "$WARD_RESULTS_HOME"
    cp -r "$WARD_RESULTS/." "$WARD_RESULTS_HOME/" 2>/dev/null || true
    echo "[$(date +%T)] results copied to $WARD_RESULTS_HOME"
  fi
}
cleanup_node() {
  stage_out_results
  [ -n "$SCRATCH" ] && [ -d "$SCRATCH" ] && rm -rf "$SCRATCH"
}
trap cleanup_node EXIT SIGINT SIGTERM
mkdir -p "$SCRATCH" "$WARD_RESULTS"
export TMPDIR="$SCRATCH"
