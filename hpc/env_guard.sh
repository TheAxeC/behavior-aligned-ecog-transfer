# Interpreter guard. Source AFTER setting PYTHONPATH to the packed env's site-packages.
#
# This cluster is not homogeneous. The env pattern runs the node's SYSTEM /usr/bin/python3 against
# a venv tree built for one CPython minor version. Most nodes are Ubuntu 22.04 with python3.10, but
# some are Ubuntu 24.04 with python3.12 (ctit088, verified 2026-08-18). On those, every 3.10-built
# extension module fails with `undefined symbol: _PyCode_SetExtra`, and torch masks it behind a
# generic "Failed to load PyTorch C extensions" message that points at the wrong thing entirely.
# Fifteen array tasks died that way before this guard existed.
ENV_PY=$(basename "$(dirname "${PYTHONPATH%%:*}")")   # .../lib/python3.10/site-packages -> python3.10
SYS_PY="python$(/usr/bin/python3 -c 'import sys; print("%d.%d" % sys.version_info[:2])')"
if [ "$ENV_PY" != "$SYS_PY" ]; then
  echo "[env_guard] ABORT on $(hostname): system interpreter is $SYS_PY but the packed env is" >&2
  echo "            built for $ENV_PY, so every extension module will fail to load." >&2
  echo "  fix: resubmit excluding this node (#SBATCH --exclude=$(hostname)), or repack the env" >&2
  echo "       against $SYS_PY. Node OS: $(grep -h PRETTY_NAME /etc/os-release | cut -d= -f2-)" >&2
  exit 1
fi
echo "[env_guard] $(hostname): $SYS_PY matches the packed env ($ENV_PY)"
