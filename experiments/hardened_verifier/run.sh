#!/usr/bin/env bash
# TMin-4B-Hardened-Verifier: train base Qwen3.5-4B on the fast-rotating pool of
# screened TMax v1.1 tasks (hardened verifiers), verifier reward only, on four GPUs:
#
#   CUDA_VISIBLE_DEVICES=0,1,2,3 experiments/hardened_verifier/run.sh
#
# Anything passed goes straight to `rl` as overrides, e.g. to continue a stopped run:
#
#   run.sh --resume.dir $PWD/workspace/experiments/hardened_verifier/runs/<run>/output/<run>/checkpoints/step_<N>
#
# Every 25th step's weights are kept as a servable model under <run>/weights/
# for evaluation along the way (TARL_SAVE_WEIGHTS_EVERY overrides the 25).
set -euo pipefail
experiment_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
repo="$(cd -- "${experiment_dir}/../.." && pwd)"
cd "${repo}"

# Every generated artifact goes to TARL_WORKSPACE (default: the repository's
# workspace/). Refuse container-local storage, which would lose the run.
export TARL_WORKSPACE="${TARL_WORKSPACE:-${repo}/workspace}"
mount_type="$(findmnt -n -o FSTYPE -T "${TARL_WORKSPACE}")"
case "${mount_type}" in
    overlay|rootfs|tmpfs|"")
        echo "refusing disposable ${mount_type:-unknown} storage at ${TARL_WORKSPACE}" >&2
        exit 1
        ;;
esac

# Widen prime-rl's sampler union in every process the launcher spawns, so the
# config's `streaming_pool` sampler parses. See experiments/_pythonpath/sitecustomize.py.
export PYTHONPATH="${repo}/experiments/_pythonpath${PYTHONPATH:+:${PYTHONPATH}}"
export TARL_REGISTER_STREAMING_POOL=1
export TARL_SAVE_WEIGHTS_EVERY="${TARL_SAVE_WEIGHTS_EVERY:-25}"

config="experiments/hardened_verifier/rl.toml"
experiment="hardened_verifier"

# A backstop only; the run stops itself at max_steps. Thirty days unless
# overridden.
timeout_sec="${TARL_TIMEOUT_SEC:-2592000}"

exec timeout --foreground --signal=TERM "${timeout_sec}" \
    bash experiments/_run_prime_rl.sh "${experiment}" "${config}" "Qwen/Qwen3.5-4B" "$@"
