# Interpreter guard, sourced by hpc/env_stage.sh once it has set PY, STAGE and ENV_NAME; sets ENV_PY.
# The env's site-packages folder is named after the Python the env was built with (lib/python3.10). $PY must be that
# minor version, or every compiled package fails to load: the error is `undefined symbol: _PyCode_SetExtra`, which torch
# reports as a generic "Failed to load PyTorch C extensions". The Python the env carries always matches; an ENV_PYTHON
# set by hand may not.
ENV_PY=$(ls "$STAGE/$ENV_NAME/lib" | grep -m1 '^python3\.')
NODE_PY=$("$PY" -c 'import sys; print("python%d.%d" % sys.version_info[:2])')
if [ "$ENV_PY" != "$NODE_PY" ]; then
  echo "[env_guard] ABORT on $(hostname): $PY is $NODE_PY but the packed env is built for $ENV_PY," >&2
  echo "            so every extension module will fail to load." >&2
  echo "  fix: leave ENV_PYTHON empty to use the Python the env carries, or set it to a $ENV_PY" >&2
  exit 1
fi
echo "[env_guard] $(hostname): $PY is $NODE_PY and matches the packed env"
