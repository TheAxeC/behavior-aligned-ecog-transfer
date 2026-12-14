#!/bin/bash
# Builds a packed Python env of this project on the cluster login node's /tmp and packs it to ~/envs/<name>.tar.gz;
# hpc/env_stage.sh extracts it to node-local disk in each job. An env on the shared home file system imports slowly.
# Installing packages is the only thing this does on the login node; nothing is computed there.
# Each env carries its own Python (hpc/python.sh), fetched unless ENV_PYTHON is set, and installs the exact packages of
# its lock file. Run on the login node, from code/:
#   bash -l hpc/env_build.sh afnet_env3   the env of every job except the CORTEG jobs and ward_ajile_prep.slurm:
#                                         Python 3.10.12, hpc/requirements-lock-afnet_env3.txt, top folder afnet_env
#   bash -l hpc/env_build.sh corteg_env   the env of ward_corteg_prep, ward_corteg_run, ward_corteg_repro and
#                                         ward_ajile_prep: Python 3.10.12, hpc/requirements-lock-corteg_env.txt
#   bash -l hpc/env_build.sh              both
set -euo pipefail
export PYTHONNOUSERSITE=1   # pip ignores ~/.local, so every locked package is installed into the env itself
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
source "$HERE/python.sh"
export TMPDIR=/tmp

build_env() {
  local name="$1" env_name pyver check lock tarball build pybin cu
  local -a extra=()
  case "$name" in
    afnet_env3) env_name=afnet_env;  pyver=3.10.12; check="import numpy, scipy, sklearn, torch, matplotlib" ;;
    corteg_env) env_name=corteg_env; pyver=3.10.12; check="import numpy, torch" ;;
    *) echo "ERROR: env_build.sh builds afnet_env3 or corteg_env, not '$name'" >&2; exit 1 ;;
  esac
  lock="$HERE/requirements-lock-$name.txt"
  [ -f "$lock" ] || { echo "ERROR: $lock is missing" >&2; exit 1; }
  tarball="$HOME/envs/$name.tar.gz"
  build="/tmp/$USER/${name}_build"
  rm -rf "$build"; mkdir -p "$build"
  echo "##### ENV BUILD $name on $(hostname) $(date) #####"
  if [ -n "${ENV_PYTHON:-}" ]; then
    pybin="$ENV_PYTHON"
  else
    fetch_python "$pyver" "$build/$env_name"
    pybin="$build/$env_name/python/bin/python3"
  fi
  "$pybin" --version
  "$pybin" -m venv "$build/$env_name"
  # A torch pinned with a CUDA suffix (torch==2.x.y+cu121) is served only by the PyTorch index of that CUDA version.
  cu=$(grep -o -m1 '+cu[0-9]*' "$lock" || true)
  [ -n "$cu" ] && extra=(--extra-index-url "https://download.pytorch.org/whl/${cu#+}")
  "$build/$env_name/bin/python" -m pip install --no-cache-dir --no-deps ${extra[@]+"${extra[@]}"} -r "$lock"
  "$build/$env_name/bin/python" -c "$check; print('env $name OK')"
  mkdir -p "$(dirname "$tarball")"
  tar czf "$tarball" -C "$build" "$env_name"
  ls -la "$tarball"
  rm -rf "$build"
  echo "##### ENV BUILD $name DONE $(date) #####"
}

if [ $# -eq 0 ]; then set -- afnet_env3 corteg_env; fi
for name in "$@"; do build_env "$name"; done
