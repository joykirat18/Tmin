#!/usr/bin/env bash
# Shared provenance-preserving launcher for the prime-rl training experiments.
#
#   CUDA_VISIBLE_DEVICES=0,1,2,3 bash experiments/_run_prime_rl.sh [--node NODE.toml] \
#       EXPERIMENT CONFIG.toml MODEL [extra rl overrides...]
#
# Each experiment's run.sh calls this. It checks that the number of visible GPUs
# matches the config, claims an immutable run directory under
# workspace/experiments/EXPERIMENT/runs/, picks a free port block, records a
# run.json, and runs prime-rl's `rl` from third_party/prime-rl. PRIME_RL_VENV
# may name the prime-rl environment (default third_party/prime-rl/.venv).
set -euo pipefail

# A node overlay, when the caller passes one, is a second config file merged
# over the first. prime-rl's loader deep-merges every `@` file it is given in
# order, so the experiment file can describe the recipe and say nothing about
# how many cards this machine has, while the node file says only that. Neither
# repeats the other, and which pair to use is hard-coded by the run script
# rather than remembered at a prompt.
node_rel=""
while [ "$#" -gt 0 ]; do
    case "$1" in
        --node) node_rel="${2:?--node requires a config path}"; shift 2 ;;
        *) break ;;
    esac
done

experiment="${1:?experiment id required}"
config_rel="${2:?config path required}"
model="${3:?model name required}"
shift 3
# Anything further goes to `rl` untouched. Ports are the reason this exists:
# two experiments on one host collide on the router, its Prometheus exporter,
# the engine, the DP RPC channel and the rollout transport, and which ports a
# second run should use is a property of that moment rather than of the
# experiment, so it does not belong in the committed config.
overrides=("$@")
visible_devices="${CUDA_VISIBLE_DEVICES:?set CUDA_VISIBLE_DEVICES to the GPUs this experiment asks for}"

here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
repo="$(cd "${here}/.." && pwd)"
prime="${repo}/third_party/prime-rl"
prime_venv="${PRIME_RL_VENV:-${prime}/.venv}"
config="${repo}/${config_rel}"
node_config=""
if [ -n "${node_rel}" ]; then
    node_config="${repo}/${node_rel}"
    [ -f "${node_config}" ] || { echo "node config not found: ${node_config}" >&2; exit 1; }
fi

# Monitors read credentials from the environment; the gitignored root .env is
# the only place they live. `uv run` does not load it, and the run executes
# from third_party/prime-rl, so export it here or wandb aborts the orchestrator
# with "No API key configured".
if [ -f "${repo}/.env" ]; then
    set -a
    # shellcheck disable=SC1091
    . "${repo}/.env"
    set +a
fi

[ -f "${config}" ] || { echo "config not found: ${config}" >&2; exit 1; }
[ -d "${prime_venv}" ] || { echo "prime-rl environment not found: ${prime_venv}" >&2; exit 1; }

# How many cards this experiment needs is the config's business, not a constant
# here: a recipe that gives vLLM two GPUs needs four, one that gives it one
# needs three. prime-rl assigns the inference GPUs first and the trainer's
# after, so the count has to match or the trainer silently lands on a card the
# sampler already holds.
# Read alongside the two fields the provenance record reports, so that record
# describes the run that happened rather than the run this launcher was written
# for. They were constants here once, and a 100-step run at 32,768 filed itself
# as 200 steps at 65,536.
read -r required steps seq_len trainer_cp <<<"$(uv run python - "${config}" "${node_config}" "${overrides[@]}" <<'PY'
import sys
import tomllib
from pathlib import Path

def merge(base: dict, over: dict) -> dict:
    """The deep merge prime-rl's own loader applies to repeated `@` files."""
    out = dict(base)
    for key, value in over.items():
        if isinstance(out.get(key), dict) and isinstance(value, dict):
            out[key] = merge(out[key], value)
        else:
            out[key] = value
    return out


config = tomllib.loads(Path(sys.argv[1]).read_text())
if sys.argv[2]:
    config = merge(config, tomllib.loads(Path(sys.argv[2]).read_text()))
# These command-line fields also appear in our compact provenance record.
for index, arg in enumerate(sys.argv[3:]):
    key, _, value = arg.partition("=")
    if key in ("--max-steps", "--seq-len"):
        config[key[2:].replace("-", "_")] = int(value or sys.argv[3:][index + 1])
deployment = config.get("deployment", {})
trainer = config.get("trainer", {}).get("model", {})
print(
    deployment.get("num_infer_gpus", 0) + deployment.get("num_train_gpus", 0),
    config.get("max_steps", 0),
    config.get("seq_len", 0),
    trainer.get("cp", 1),
)
PY
)"

IFS=',' read -r -a cards <<< "${visible_devices}"
if [ "${#cards[@]}" -ne "${required}" ]; then
    echo "${experiment} requires exactly ${required} visible GPUs (num_infer_gpus +" \
         "num_train_gpus in ${node_rel:-${config_rel}});" \
         "CUDA_VISIBLE_DEVICES=${visible_devices}" >&2
    exit 2
fi

# Training configs name corpora and rubrics relative to prime-rl's directory
# (../../workspace/...), so a run's workspace must be the repository's own workspace/.
# For a larger disk, make workspace/ itself a mount point or a symlink to it.
workspace="${repo}/workspace"
if [ -n "${TARL_WORKSPACE:-}" ] && \
    [ "$(realpath -m "${TARL_WORKSPACE}")" != "$(realpath -m "${workspace}")" ]; then
    echo "TARL_WORKSPACE=${TARL_WORKSPACE} differs from ${workspace}: training configs read" \
         "../../workspace from third_party/prime-rl. Point workspace/ at that disk instead" \
         "(mount or symlink) and unset TARL_WORKSPACE." >&2
    exit 2
fi
runs="${workspace}/experiments/${experiment}/runs"
mkdir -p "${runs}"
timestamp="$(date -u +%Y%m%dT%H%M%SZ)"
sha="$(git -C "${repo}" rev-parse --short HEAD)"
for number in $(seq -w 1 9999); do
    run_id="r${number}_${timestamp}_${sha}"
    run_dir="${runs}/${run_id}"
    if mkdir "${run_dir}" 2>/dev/null; then
        break
    fi
done
[ -d "${run_dir:-}" ] || { echo "could not claim an immutable run directory" >&2; exit 1; }

# Extract launcher-owned node metadata into the run record. prime-rl receives
# an immutable JSON overlay containing only its own settings.
launcher_settings="${run_dir}/launcher.json"
if [ -n "${node_config}" ]; then
    uv run python - "${config}" "${node_config}" "${run_dir}" "${overrides[@]}" <<'NODE_PY'
import json
import sys
from pathlib import Path
from terminal_agents_rl.launch_config import prepare_node

recipe, node, run = map(Path, sys.argv[1:4])
settings = prepare_node(recipe, node, run / "node.json", sys.argv[4:])
(run / "launcher.json").write_text(json.dumps(settings, indent=2) + "\n")
NODE_PY
    node_effective="${run_dir}/node.json"
else
    node_effective=""
    printf '%s\n' '{"training_buffer_gib": 0}' > "${launcher_settings}"
fi
buffer_gib="$(uv run python -c 'import json,sys; print(json.load(open(sys.argv[1]))["training_buffer_gib"])' "${launcher_settings}")"

# Every port prime-rl binds is fixed by default, so a second experiment on this
# host dies on whichever one it reaches first -- and it reaches them one at a
# time, so moving them by hand costs an attempt per port. Six settings travel
# together, including one that is a port only by implication: the
# orchestrator's `base_url`, which prime-rl cross-checks against the inference
# server, and which `--dry-run` returns too early to verify. So the block is
# claimed here rather than remembered at the call site.
mapfile -t port_flags < <(uv run python - <<'PORTS_PY'
import socket

# Offsets step by 10 so that one run's env servers, which take a port each from
# their base, cannot reach into the next run's block.
PORTS = {
    "inference.server.port": 8000,
    "inference.backend_port": 8100,
    "inference.vllm.data-parallel-rpc-port": 13345,
    "orchestrator.rollout-transport.port": 5555,
    "orchestrator.env-server-base-port": 5000,
}
# Settings that must carry another's value rather than one of their own. Both
# ends of the rollout transport are configured separately, and moving only the
# orchestrator's leaves the trainer listening on the default -- which is another
# run's socket, so its trainer consumes that run's episodes and its own
# orchestrator fills a queue nobody reads. Nothing reports that: both trainers
# step, and only the missing orchestrator-side metrics give it away.
ALIASES = {"trainer.rollout-transport.port": "orchestrator.rollout-transport.port"}
# prime-rl derives the router's Prometheus exporter from the server port and
# never exposes it as a setting, so it is checked for freedom but not passed.
PROMETHEUS_FROM_SERVER = 21000


def free(port: int) -> bool:
    with socket.socket() as probe:
        try:
            probe.bind(("0.0.0.0", port))
        except OSError:
            return False
    return True


for offset in range(0, 500, 10):
    wanted = [base + offset for base in PORTS.values()]
    wanted.append(PORTS["inference.server.port"] + offset + PROMETHEUS_FROM_SERVER)
    if all(free(port) for port in wanted):
        for name, base in PORTS.items():
            print(f"--{name}")
            print(base + offset)
        for alias, source in ALIASES.items():
            print(f"--{alias}")
            print(PORTS[source] + offset)
        print("--orchestrator.model.client.base-url")
        print(f"http://localhost:{PORTS['inference.server.port'] + offset}/v1")
        break
else:
    raise SystemExit("no free port block for this run")
PORTS_PY
)

command=(uv run --no-sync rl @ "${config}")
if [ -n "${node_effective}" ]; then command+=(@ "${node_effective}"); fi
command+=(--output-dir "${run_dir}/output"
    --run.name "${run_id}" "${port_flags[@]}" "${overrides[@]+"${overrides[@]}"}")

# Dry-run config validation must never borrow memory or start a holder.
buffer_enabled=true
for arg in "${overrides[@]}"; do
    if [[ "${arg}" == --dry-run || "${arg}" == --dry-run=true ]]; then buffer_enabled=false; fi
done
if [[ "${buffer_enabled}" == true && "${buffer_gib}" != 0 && "${buffer_gib}" != 0.0 ]]; then
    command=("${prime_venv}/bin/python" -m terminal_agents_rl.training_buffer run
        --settings "${launcher_settings}" --record "${run_dir}/training-buffer.json"
        -- "${command[@]}")
fi

dirty=false
if [ -n "$(git -C "${repo}" status --porcelain)" ]; then dirty=true; fi
printf -v command_text '%q ' "${command[@]}"
uv run python - "${run_dir}/run.json" "${experiment}" "${run_id}" "${timestamp}" \
    "${sha}" "${dirty}" "${visible_devices}" "${model}" "${steps}" "${config}" \
    "${command_text}" "${seq_len}" "${trainer_cp}" "${node_config}" <<'PY'
import json
import sys
from pathlib import Path

(
    path,
    experiment,
    run_id,
    started,
    sha,
    dirty,
    devices,
    model,
    steps,
    config,
    command,
    seq_len,
    trainer_cp,
    node,
) = sys.argv[1:]
record = {
    "experiment": experiment,
    "run_id": run_id,
    "started_at": started,
    "status": "running",
    "git_sha": sha,
    "git_dirty": dirty == "true",
    "argv": command.strip(),
    "devices": devices,
    "model": model,
    "seq_len": int(seq_len),
    "trainer_cp": int(trainer_cp),
    "steps": int(steps),
    "seed": None,
    "resolved_config": config,
    "node_config": node or None,
    "launcher_settings": str(Path(path).parent / "launcher.json"),
    "training_buffer_record": str(Path(path).parent / "training-buffer.json"),
    "output_dir": str(Path(path).parent / "output"),
}
Path(path).write_text(json.dumps(record, indent=2) + "\n")
PY

echo "run=${run_id} experiment=${experiment} model=${model} steps=${steps} visible_devices=${visible_devices}"
# Fail now, not hours in, if the weight saver cannot find the base model's config and tokenizer
# (it runs in the background and would otherwise die silently, leaving no weights/step_N).
if [ "${TARL_SAVE_WEIGHTS_EVERY:-0}" -gt 0 ]; then
    uv run python "${repo}/scripts/save_broadcasts.py" "${run_dir}" --check --model "${model}" || {
        echo "weight saver cannot resolve ${model}: download the base model first" >&2
        exit 1
    }
fi
# Every process of the run (env servers included) can find the run's directory,
# e.g. the rollout judge, which archives its verdicts under it.
export TARL_RUN_DIR="${run_dir}"
set +e
(
    cd "${prime}"
    export UV_PROJECT_ENVIRONMENT="${prime_venv}"
    exec "${command[@]}"
) > >(tee "${run_dir}/train.log") 2>&1 &
training_pid=$!
# Optionally keep every Nth step's weights as a servable model under
# ${run_dir}/weights, for evaluation along the way. prime-rl keeps only the
# last two weight broadcasts, and checkpoints are rotated by [ckpt].
saver=(uv run python "${repo}/scripts/save_broadcasts.py"
    "${run_dir}" --every "${TARL_SAVE_WEIGHTS_EVERY:-0}" --model "${model}")
saver_pid=""
if [ "${TARL_SAVE_WEIGHTS_EVERY:-0}" -gt 0 ]; then
    "${saver[@]}" >> "${run_dir}/save_broadcasts.log" 2>&1 &
    saver_pid=$!
fi
# A cancellation of this shell must wait for the supervisor's cleanup before
# the caller (e.g. a GPU scheduler) is allowed to reclaim the cards.
stop_training() {
    trap '' TERM INT
    kill -TERM "${training_pid}" 2>/dev/null || true
    wait "${training_pid}"
}
trap stop_training TERM INT
wait "${training_pid}"
status=$?
trap - TERM INT
if [ -n "${saver_pid}" ]; then
    kill -TERM "${saver_pid}" 2>/dev/null || true
    wait "${saver_pid}" 2>/dev/null
    # The last broadcasts may have landed after the watcher's final poll.
    "${saver[@]}" --once --poll-sec 1 >> "${run_dir}/save_broadcasts.log" 2>&1
fi
set -e

finished="$(date -u +%Y%m%dT%H%M%SZ)"
uv run python - "${run_dir}/run.json" "${finished}" "${status}" <<'PY'
import json
import sys
from pathlib import Path

path, finished, exit_code = sys.argv[1:]
record = json.loads(Path(path).read_text())
record.update(
    {
        "finished_at": finished,
        "status": "complete" if exit_code == "0" else "failed",
        "exit_code": int(exit_code),
    }
)
Path(path).write_text(json.dumps(record, indent=2) + "\n")
PY

echo "run=${run_id} status=${status} artifacts=${run_dir}"
exit "${status}"
