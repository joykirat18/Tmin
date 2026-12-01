#!/usr/bin/env bash
# Stage 2 (updates 50-200) of TMin-4B-Unhardened-Verifier: continue
# unhardened_verifier_stage1 from its step-50 checkpoint with a rotating pool, on four GPUs:
#
#   CUDA_VISIBLE_DEVICES=0,1,2,3 experiments/unhardened_verifier/run.sh
#
# By default it resumes from the step-50 checkpoint of the newest
# unhardened_verifier_stage1 run under TARL_WORKSPACE. To start from another
# stage-1 checkpoint, or to continue this run after a stop, set RESUME_DIR:
#
#   RESUME_DIR=$PWD/workspace/experiments/unhardened_verifier/runs/<run>/output/<run>/checkpoints/step_<N> run.sh
#
# Anything passed goes straight to `rl` as overrides.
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

config="experiments/unhardened_verifier/rl.toml"
experiment="unhardened_verifier"
if [ -z "${RESUME_DIR:-}" ]; then
    # Newest stage-1 run's permanent step-50 checkpoint (rl.toml keeps every 50th).
    RESUME_DIR="$(ls -d "${TARL_WORKSPACE}"/experiments/unhardened_verifier_stage1/runs/*/output/*/checkpoints/step_50 2>/dev/null | sort | tail -n 1 || true)"
fi
resume="${RESUME_DIR:?no stage-1 step-50 checkpoint found; run unhardened_verifier_stage1 first or set RESUME_DIR}"
[ -d "${resume}/orchestrator" ] && [ -d "${resume}/trainer" ] || { echo "not a checkpoint: ${resume}" >&2; exit 1; }

# A backstop only; the run stops itself at max_steps. Thirty days unless
# overridden.
timeout_sec="${TARL_TIMEOUT_SEC:-2592000}"

exec timeout --foreground --signal=TERM "${timeout_sec}" \
    bash experiments/_run_prime_rl.sh "${experiment}" "${config}" "Qwen/Qwen3.5-4B" --resume.dir "${resume}" "$@"
