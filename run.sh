#!/usr/bin/env bash
set -euo pipefail
here="$(cd -- "$(dirname -- "$0")" && pwd -P)"
if [[ -n "${GAMMA_ZERO_PYTHON:-}" ]]; then
    py="$GAMMA_ZERO_PYTHON"
elif [[ -x "$here/.venv/bin/python" ]]; then
    py="$here/.venv/bin/python"
elif [[ -x "$here/../envs/gamma-zero/bin/python" ]]; then
    py="$here/../envs/gamma-zero/bin/python"
else
    py=python3
fi
exec "$py" -I -B -u "$here/benchmark/run_eval.py" "$@"
