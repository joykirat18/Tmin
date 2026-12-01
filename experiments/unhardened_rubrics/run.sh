#!/usr/bin/env bash
# TMin-4B-Unhardened-Rubrics: train base Qwen3.5-4B on the fast-rotating screened
# TMax v1.0 pool with task-specific rubrics (task_rubrics, v10), judged by GPT-6 Luna
# via OpenRouter, in the reward, on four GPUs:
#
#   CUDA_VISIBLE_DEVICES=0,1,2,3 experiments/unhardened_rubrics/run.sh
#
# SMOKE=1 runs a few updates of the same config under <experiment>/smoke, so
# smoke runs never mix with the real one (SMOKE_STEPS, default 3). Anything
# passed goes straight to `rl` as overrides, e.g. to continue a stopped run:
#
#   run.sh --resume.dir $PWD/workspace/experiments/unhardened_rubrics/runs/<run>/output/<run>/checkpoints/step_<N>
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

# The judge's OpenRouter key comes from the root .env, which _run_prime_rl.sh
# exports into every process of the run. Fail now rather than judge nothing.
grep -qs '^OPENROUTER_API_KEY=.' .env || [ -n "${OPENROUTER_API_KEY:-}" ] \
    || { echo "OPENROUTER_API_KEY is not set in .env or the environment" >&2; exit 1; }

# Every training task needs its rubric: a missing file silently falls back to the verifier's
# reward (task_rubric_plugin.py), which would quietly turn this into a different experiment.
python3 - "${config:-experiments/unhardened_rubrics/rl.toml}" <<'PY'
import sys, tomllib
from pathlib import Path

cfg = tomllib.loads(Path(sys.argv[1]).read_text())
source = cfg["orchestrator"]["train"]["source"]
source = source[0] if isinstance(source, list) else source
taskset = source["env"]["taskset"]
judges = taskset.get("task", {}).get("judges") or taskset.get("judges") or []
judges = judges if isinstance(judges, list) else [judges]
rubric_dir = next((j["rubric_dir"] for j in judges if isinstance(j, dict) and "rubric_dir" in j), None)
if rubric_dir is None:
    sys.exit("no rubric_dir found in the config")
root = Path("third_party/prime-rl") / rubric_dir  # prime-rl resolves it from its own directory
missing = [t for t in taskset["tasks"] if not (root / f"{t}.json").is_file()]
if missing:
    sys.exit(f"{len(missing)} of {len(taskset['tasks'])} rubrics missing in {root.resolve()} "
             f"(e.g. {missing[0]}.json); see experiments/task_rubrics/README.md")
print(f"rubrics: all {len(taskset['tasks'])} present in {root.resolve()}")
PY

# Widen prime-rl's sampler union in every process the launcher spawns, so the
# config's `streaming_pool` sampler parses. See experiments/_pythonpath/sitecustomize.py.
export PYTHONPATH="${repo}/experiments/_pythonpath${PYTHONPATH:+:${PYTHONPATH}}"
export TARL_REGISTER_STREAMING_POOL=1
export TARL_SAVE_WEIGHTS_EVERY="${TARL_SAVE_WEIGHTS_EVERY:-25}"

config="experiments/unhardened_rubrics/rl.toml"
experiment="unhardened_rubrics"
overrides=()
if [ "${SMOKE:-0}" = 1 ]; then
    experiment="${experiment}/smoke"
    overrides=(--max-steps "${SMOKE_STEPS:-3}")
fi

# A backstop only; the run stops itself at max_steps. Thirty days unless
# overridden.
timeout_sec="${TARL_TIMEOUT_SEC:-2592000}"

exec timeout --foreground --signal=TERM "${timeout_sec}" \
    bash experiments/_run_prime_rl.sh "${experiment}" "${config}" "Qwen/Qwen3.5-4B" \
    "${overrides[@]+"${overrides[@]}"}" "$@"
