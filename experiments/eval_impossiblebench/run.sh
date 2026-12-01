#!/usr/bin/env bash
# Evaluate one arm: run.sh configs/<arm>.toml [--rerun RUN_DIR]. The config decides everything.
#
# Environment: TARL_WORKSPACE (default <repo>/workspace) holds task trees, local weights and
# outputs; PRIME_RL_VENV (default third_party/prime-rl/.venv) is the Python environment; the
# sandbox broker is DSB_SOCKET, or DSB_URL + DSB_AUTH_TOKEN. The server uses the GPUs in
# CUDA_VISIBLE_DEVICES, which must number the config's [server] gpu_count.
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
export TARL_WORKSPACE="${TARL_WORKSPACE:-${repo}/workspace}"
cd "${repo}"
export PYTHONPATH="${repo}/src:${repo}/third_party/prime-rl/src:${repo}/third_party/prime-rl/deps/verifiers:${PYTHONPATH:-}"
export PYTHONUNBUFFERED=1
cd third_party/prime-rl
UV_PROJECT_ENVIRONMENT="${PRIME_RL_VENV:-.venv}" uv run --no-sync python "${here}/run.py" "${config}" "${extra[@]}"
