#!/usr/bin/env bash
# Run one TB-Lite or TB 2.1 evaluation:
#
#   CUDA_VISIBLE_DEVICES=0,1,2,3 experiments/eval_terminalbench/run_one.sh {tblite|tb21} CONFIG [--rerun RUN_DIR]
#
# CONFIG is a config stem under {tblite,tb21}/configs/, e.g. tmin_4b_step100. The config's
# [server] gpu_count must match the number of visible GPUs (4 for every committed config).
#
# Environment:
#   TARL_WORKSPACE   persistent workspace for outputs, task trees and local weights
#                    (default: <repo>/workspace)
#   DSB_URL + DSB_AUTH_TOKEN, or DSB_SOCKET (+ DSB_AUTH_TOKEN)
#                    the sandbox broker that runs the task containers
#   PRIME_RL_VENV    the Python environment with vLLM, verifiers and this repo installed
#                    (default: <repo>/third_party/prime-rl/.venv)
set -euo pipefail
bench="${1:?bench: tblite or tb21}"
name="${2:?config stem, e.g. tmin_4b_step100}"
shift 2

here="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
repo="$(cd -- "${here}/../.." && pwd)"
config="${here}/${bench}/configs/${name%.toml}.toml"
[ -f "${config}" ] || { echo "no config: ${config}" >&2; exit 1; }
: "${CUDA_VISIBLE_DEVICES:?set CUDA_VISIBLE_DEVICES to the GPUs for the server}"
venv="${PRIME_RL_VENV:-${repo}/third_party/prime-rl/.venv}"
[ -x "${venv}/bin/python" ] || { echo "no Python environment at ${venv}" >&2; exit 1; }

export TARL_WORKSPACE="${TARL_WORKSPACE:-${repo}/workspace}"
mkdir -p "${TARL_WORKSPACE}"
[ -n "${DSB_AUTH_TOKEN:-}" ] || { echo "set DSB_AUTH_TOKEN for the sandbox broker" >&2; exit 1; }
if [ -n "${DSB_URL:-}" ]; then
    unset DSB_SOCKET
    curl -fsS --max-time 5 "${DSB_URL}/health" >/dev/null \
        || { echo "broker ${DSB_URL} unhealthy" >&2; exit 1; }
elif [ -z "${DSB_SOCKET:-}" ]; then
    echo "set DSB_URL (remote broker) or DSB_SOCKET (local broker)" >&2
    exit 1
fi

# No VLLM_API_KEY: vLLM enables key auth when it is set, and the runner's readiness probe sends
# no key. Unset, the client sends "EMPTY".
unset VLLM_API_KEY
export PYTHONUNBUFFERED=1
# run.py imports its sibling score.py; library code comes from the environment.
export PYTHONPATH="${here}/${bench}"
cd "${repo}"
exec "${venv}/bin/python" "${here}/${bench}/run.py" "${config}" "$@"
