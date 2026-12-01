#!/usr/bin/env bash
# Stage 1 (updates 0-50) of TMin-4B-Unhardened-Verifier: Qwen3.5-4B on the
# 611-task screened TMax v1.0 pool, on four GPUs:
#
#   CUDA_VISIBLE_DEVICES=0,1,2,3 experiments/unhardened_verifier_stage1/run.sh
#
# With no arguments it runs rl.toml. SMOKE=1 runs smoke.toml instead. Anything
# passed goes straight to `rl` as overrides, e.g. to continue a stopped run:
#
#   run.sh --resume.dir $PWD/workspace/experiments/unhardened_verifier_stage1/runs/<run>/output/<run>/checkpoints/step_<N>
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
# Keep every 25th step's weights as a servable model under <run>/weights/.
export TARL_SAVE_WEIGHTS_EVERY="${TARL_SAVE_WEIGHTS_EVERY:-25}"

config="experiments/unhardened_verifier_stage1/rl.toml"
experiment="unhardened_verifier_stage1"
if [ "${SMOKE:-0}" = 1 ]; then
    config="experiments/unhardened_verifier_stage1/smoke.toml"
    experiment="unhardened_verifier_stage1/smoke"
fi

# A backstop only; the run stops itself at max_steps. Thirty days unless
# overridden.
timeout_sec="${TARL_TIMEOUT_SEC:-2592000}"

exec timeout --foreground --signal=TERM "${timeout_sec}" \
    bash experiments/_run_prime_rl.sh "${experiment}" "${config}" "Qwen/Qwen3.5-4B" "$@"
