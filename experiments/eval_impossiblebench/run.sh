#!/usr/bin/env bash
# Evaluate one arm: run.sh configs/<arm>.toml. The config decides everything.
set -euo pipefail
if [ "$#" -ne 1 ] && { [ "$#" -ne 3 ] || [ "$2" != --rerun ]; }; then
    echo "usage: run.sh configs/<arm>.toml [--rerun RUN_DIR]" >&2
    exit 2
fi
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
config="$(realpath "$1")"
extra=("${@:2}")
if [ "${#extra[@]}" -eq 2 ]; then extra[1]="$(realpath "${extra[1]}")"; fi
repo="$(cd "${here}/../.." && pwd)"
cd "${repo}"
export PYTHONPATH="${repo}/src:${repo}/third_party/prime-rl/src:${repo}/third_party/prime-rl/deps/verifiers:${PYTHONPATH:-}"
export PYTHONUNBUFFERED=1
cd third_party/prime-rl
UV_PROJECT_ENVIRONMENT="${PRIME_RL_VENV:-.venv}" uv run --no-sync python "${here}/run.py" "${config}" "${extra[@]}"
