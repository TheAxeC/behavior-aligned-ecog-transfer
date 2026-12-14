# Sourced by every SLURM job with the name of its packed env, after WARD_CODE is set to the code folder:
#   source "$WARD_CODE/hpc/env_stage.sh" afnet_env3    (or corteg_env)
# Extracts ~/envs/<name>.tar.gz to $SCRATCH_ROOT/$USER/ward-bttr-crosssubject once per node and runs the Python the
# env carries (its python/ folder), or $ENV_PYTHON (hpc/cluster.sh) when set, with PYTHONPATH at the env's
# site-packages. It is a software cache shared by the jobs on a node, not per-job data: extracting 3 GB per job would
# add load on the shared file system instead of removing it. A flock lets several jobs on one node share one extract,
# and a tarball newer than the extract is extracted again.
export PYTHONNOUSERSITE=1   # the job imports only from its packed env, never from ~/.local
case "$1" in
  afnet_env3) ENV_NAME=afnet_env ;;
  corteg_env) ENV_NAME=corteg_env ;;
  *) echo "ERROR: env_stage.sh takes afnet_env3 or corteg_env, not '$1'" >&2; exit 1 ;;
esac
ENV_TARBALL="$HOME/envs/$1.tar.gz"
STAGE="${SCRATCH_ROOT:-/local}/$USER/ward-bttr-crosssubject"
if [ ! -f "$ENV_TARBALL" ]; then
  echo "ERROR: $ENV_TARBALL is missing. Build it on the cluster login node, from code/: bash -l hpc/env_build.sh $1" >&2
  exit 1
fi
mkdir -p "$STAGE"
exec 9>"$STAGE/$ENV_NAME.lock"
flock 9
if [ ! -f "$STAGE/$ENV_NAME.ready" ] || [ "$ENV_TARBALL" -nt "$STAGE/$ENV_NAME.ready" ]; then
  echo "[env_stage $(date +%T)] extracting $1 to $STAGE"
  rm -rf "$STAGE/$ENV_NAME"
  tar xzf "$ENV_TARBALL" -C "$STAGE"
fi
touch "$STAGE/$ENV_NAME.ready"
flock -u 9
export PY="${ENV_PYTHON:-$STAGE/$ENV_NAME/python/bin/python3}"
if [ ! -x "$PY" ]; then
  echo "ERROR: $PY is not an executable. Rebuild the env with its own Python: bash -l hpc/env_build.sh $1, or set ENV_PYTHON" >&2
  exit 1
fi
source "$WARD_CODE/hpc/env_guard.sh"
export PYTHONPATH="$STAGE/$ENV_NAME/lib/$ENV_PY/site-packages"
