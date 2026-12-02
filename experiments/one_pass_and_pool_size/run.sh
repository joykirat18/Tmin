#!/usr/bin/env bash
# One pool-size ablation or Single-Visit run: Qwen3.5-4B from base, 100 updates, verifier reward,
# on the task list in configs/rl-n{LABEL}.toml.
#
#   CUDA_VISIBLE_DEVICES=0,1,2,3 run.sh LABEL NODE_OVERLAY [extra rl overrides...]
#   e.g. run.sh 6837v11onepass node-a6000.toml                (Single-Visit-4B)
#        run.sh 25v11 node-a6000.toml                          (pool-size ablation, N=25)
#
# Needs PRIME_RL_VENV (the prime-rl environment, from scripts/setup_env.sh) and a remote sandbox
# broker named by DSB_URL / DSB_AUTH_TOKEN (never a local socket, so every run uses the same
# broker code and sandbox limits). SMOKE=1 runs SMOKE_STEPS (default 2) steps.
set -euo pipefail

n="${1:?pool-size label required, e.g. 25v11}"
node="${2:?node overlay required (node-a6000.toml or node-a100-80g.toml)}"
shift 2

experiment_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
repo="$(cd -- "${experiment_dir}/../.." && pwd)"
cd "${repo}"
rel="experiments/one_pass_and_pool_size"
config="${rel}/configs/rl-n${n}.toml"
[ -f "${config}" ] || { echo "no config for N=${n}: ${config}" >&2; exit 1; }
[ -f "${rel}/${node}" ] || { echo "no node overlay: ${rel}/${node}" >&2; exit 1; }

export TARL_WORKSPACE="${TARL_WORKSPACE:-${repo}/workspace}"
mount_type="$(findmnt -n -o FSTYPE -T "${TARL_WORKSPACE}")"
case "${mount_type}" in
    overlay|rootfs|tmpfs|"")
        echo "refusing disposable ${mount_type:-unknown} storage at ${TARL_WORKSPACE}" >&2
        exit 1
        ;;
esac

# Remote broker only.
unset DSB_SOCKET
[ -n "${DSB_URL:-}" ] && [ -n "${DSB_AUTH_TOKEN:-}" ] \
    || { echo "set DSB_URL and DSB_AUTH_TOKEN to the run's pinned broker" >&2; exit 1; }
curl -fsS --max-time 5 "${DSB_URL}/health" >/dev/null \
    || { echo "broker at ${DSB_URL} is not healthy" >&2; exit 1; }

# The base model comes from the local Hugging Face cache (download Qwen/Qwen3.5-4B first).
export HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-1}"

export PYTHONPATH="${repo}/experiments/_pythonpath${PYTHONPATH:+:${PYTHONPATH}}"
export TARL_REGISTER_STREAMING_POOL=1
export TARL_SAVE_WEIGHTS_EVERY="${TARL_SAVE_WEIGHTS_EVERY:-25}"

experiment="one_pass_and_pool_size/n${n}"
provenance="${TARL_WORKSPACE}/experiments/${experiment}/provenance"
mkdir -p "${provenance}"
"${PRIME_RL_VENV:?PRIME_RL_VENV must name the prime-rl environment}/bin/python" \
    "${experiment_dir}/provenance.py" "${provenance}" "${n}" "${node}"

overrides=()
if [ "${SMOKE:-0}" = 1 ]; then
    experiment="${experiment}/smoke"
    overrides=(--max-steps "${SMOKE_STEPS:-2}")
fi

timeout_sec="${TARL_TIMEOUT_SEC:-2592000}"
exec timeout --foreground --signal=TERM "${timeout_sec}" \
    bash experiments/_run_prime_rl.sh --node "${rel}/${node}" \
    "${experiment}" "${config}" "Qwen/Qwen3.5-4B" \
    "${overrides[@]+"${overrides[@]}"}" "$@"
