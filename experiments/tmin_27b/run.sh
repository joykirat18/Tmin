#!/usr/bin/env bash
# TMin-27B: the TMin-4B recipe (tmin_4b) on Qwen3.6-27B's own ZPD pool, one 8x H100 80 GB node.
#
#   CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 experiments/tmin_27b/run.sh [extra rl overrides...]
#   ... run.sh --resume.dir <checkpoint dir>       resume from a saved checkpoint
#   SMOKE=1 ... run.sh --dry-run                   config validation only
#
# Requires PRIME_RL_VENV (the prime-rl environment), TARL_WORKSPACE (persistent storage for runs,
# checkpoints and the converted task tree; default <repo>/workspace) and a sandbox broker named by
# DSB_URL / DSB_AUTH_TOKEN.
set -euo pipefail

experiment_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
repo="$(cd -- "${experiment_dir}/../.." && pwd)"
cd "${repo}"
experiment="tmin_27b"
config="experiments/${experiment}/rl.toml"
node="experiments/${experiment}/node-h100-80g.toml"
[ -f "${config}" ] || { echo "no config ${config}; run make_config.py" >&2; exit 1; }

export TARL_WORKSPACE="${TARL_WORKSPACE:-${repo}/workspace}"
mount_type="$(findmnt -n -o FSTYPE -T "${TARL_WORKSPACE}")"
case "${mount_type}" in
    overlay|rootfs|tmpfs|"")
        echo "refusing disposable ${mount_type:-unknown} storage at ${TARL_WORKSPACE}" >&2
        exit 1
        ;;
esac

unset DSB_SOCKET
[ -n "${DSB_URL:-}" ] && [ -n "${DSB_AUTH_TOKEN:-}" ] \
    || { echo "set DSB_URL and DSB_AUTH_TOKEN to the run's pinned broker" >&2; exit 1; }
curl -fsS --max-time 5 "${DSB_URL}/health" >/dev/null \
    || { echo "broker at ${DSB_URL} is not healthy" >&2; exit 1; }

export HF_HUB_OFFLINE=1
# Registers the streaming_pool sampler in every prime-rl process (as tmin_4b).
export PYTHONPATH="${repo}/experiments/_pythonpath${PYTHONPATH:+:${PYTHONPATH}}"
export TARL_REGISTER_STREAMING_POOL=1
export TARL_SAVE_WEIGHTS_EVERY="${TARL_SAVE_WEIGHTS_EVERY:-25}"

provenance="${TARL_WORKSPACE}/experiments/${experiment}/provenance"
mkdir -p "${provenance}"
"${PRIME_RL_VENV:?PRIME_RL_VENV must name the prime-rl environment}/bin/python" \
    experiments/one_pass_and_pool_size/provenance.py "${provenance}" rl.toml \
    "$(basename "${node}")"

overrides=()
if [ "${SMOKE:-0}" = 1 ]; then
    experiment="${experiment}/smoke"
    overrides=(--max-steps "${SMOKE_STEPS:-2}")
fi

timeout_sec="${TARL_TIMEOUT_SEC:-2592000}"
exec timeout --foreground --signal=TERM "${timeout_sec}" \
    bash experiments/_run_prime_rl.sh --node "${node}" \
    "${experiment}" "${config}" "Qwen/Qwen3.6-27B@8f33b98937c6031bb49e713dee3e8e185aafd26f" \
    "${overrides[@]+"${overrides[@]}"}" "$@"
