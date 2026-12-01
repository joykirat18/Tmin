#!/usr/bin/env bash
# Launch one shard of the ZPD screen on this node, detached.
#
#   CUDA_VISIBLE_DEVICES=0,1 experiments/zpd_screen_4b/launch.sh CONFIG     e.g. shard-a
#
# CONFIG names configs/CONFIG.toml; [server].gpu_count must match CUDA_VISIBLE_DEVICES.
# Requires PRIME_RL_VENV (the prime-rl environment, whose python runs the screen) and a sandbox
# broker named by DSB_URL + DSB_AUTH_TOKEN (or DSB_SOCKET). Outputs go to
# $TARL_WORKSPACE/experiments/<this experiment>/ (TARL_WORKSPACE defaults to <repo>/workspace).
# Stop a shard with: kill -TERM "$(cat $TARL_WORKSPACE/experiments/<experiment>/state/CONFIG.pid)"
set -euo pipefail

config="${1:?config name required, e.g. shard-a}"
: "${CUDA_VISIBLE_DEVICES:?set CUDA_VISIBLE_DEVICES to the GPUs this shard serves on}"

here="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
repo="$(cd -- "${here}/../.." && pwd)"
export TARL_WORKSPACE="${TARL_WORKSPACE:-${repo}/workspace}"
out="${TARL_WORKSPACE}/experiments/$(basename "${here}")"
mkdir -p "${out}/launch-logs" "${out}/state"
[ -f "${here}/configs/${config}.toml" ] || { echo "no config ${config}" >&2; exit 1; }

if [ -n "${DSB_URL:-}" ]; then
    [ -n "${DSB_AUTH_TOKEN:-}" ] || { echo "set DSB_AUTH_TOKEN for ${DSB_URL}" >&2; exit 1; }
    curl -fsS --max-time 5 "${DSB_URL}/health" >/dev/null \
        || { echo "broker ${DSB_URL} is not healthy" >&2; exit 1; }
elif [ -z "${DSB_SOCKET:-}" ]; then
    echo "set DSB_URL + DSB_AUTH_TOKEN (remote broker) or DSB_SOCKET (local broker)" >&2
    exit 1
fi

python="${PRIME_RL_VENV:?PRIME_RL_VENV must name the prime-rl environment}/bin/python"
[ -x "${python}" ] || { echo "no python in ${PRIME_RL_VENV}" >&2; exit 1; }

log="${out}/launch-logs/${config}-$(date -u +%Y%m%dT%H%M%SZ).log"
(
    prime="${repo}/third_party/prime-rl"
    export PYTHONPATH="${repo}/src:${prime}/src:${prime}/deps/verifiers"
    export PYTHONUNBUFFERED=1 HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-1}"
    cd "${repo}"
    setsid nohup "${python}" "${here}/run.py" "${here}/configs/${config}.toml" \
        > "${log}" 2>&1 < /dev/null &
    echo $! > "${out}/state/${config}.pid"
)
echo "${config} (GPUs ${CUDA_VISIBLE_DEVICES}); log ${log}"
