# Per-job scratch handling, shared by every ward SLURM job whichever env it uses. Source it after
# hpc/env_stage.sh:
#
#   source "$WARD_CODE/hpc/scratch_common.sh"
#
# It creates $SCRATCH_ROOT/$USER/$SLURM_JOB_ID on node-local disk, points TMPDIR and WARD_RESULTS at
# it, and registers a trap that copies the results to the code folder's results/ and then removes the
# folder. SLURM does not create or remove this folder: the prolog only drops caches and the epilog is a
# bare `exit 0`. Job output written to the shared home file system strains its storage server; see
# docs/HPC-UTwente-howto.md section 2a.
export SCRATCH="${SCRATCH_ROOT:-/local}/$USER/${SLURM_JOB_ID}"
export WARD_RESULTS="$SCRATCH/results"
WARD_RESULTS_HOME="${WARD_RESULTS_HOME:-$WARD_CODE/results}"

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
