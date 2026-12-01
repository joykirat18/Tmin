#!/usr/bin/env bash
# Run one evaluation:
#
#   CUDA_VISIBLE_DEVICES=0,1,2,3 experiments/eval_ood_and_hacking/run_one.sh BENCH MODEL [--rerun RUN_DIR]
#
# BENCH is a directory under configs/ (aime, aime_plain, swebv, swebv3, hvtb, ilcb, pool64) and
# MODEL a config name in it (e.g. tmin_4b_step100). The config's [server] gpu_count must match the
# number of visible GPUs. Requires:
#   - PRIME_RL_VENV: the prime-rl environment (default third_party/prime-rl/.venv);
#   - DSB_SOCKET, or DSB_URL + DSB_AUTH_TOKEN: the sandbox broker;
#   - TARL_WORKSPACE (default <repo>/workspace): task trees, weights and outputs, on persistent storage.
set -euo pipefail
bench="${1:?bench, e.g. aime}"
name="${2:?model config, e.g. tmin_4b_step100}"
shift 2

here="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
repo="$(cd -- "${here}/../.." && pwd)"
config="${here}/configs/${bench}/${name}.toml"
[ -f "${config}" ] || { echo "no config: ${config}" >&2; exit 1; }
: "${CUDA_VISIBLE_DEVICES:?set CUDA_VISIBLE_DEVICES to the GPUs named by the config ([server] gpu_count)}"
venv="${PRIME_RL_VENV:-${repo}/third_party/prime-rl/.venv}"

export TARL_WORKSPACE="${TARL_WORKSPACE:-${repo}/workspace}"
if [ -z "${DSB_SOCKET:-}" ]; then
    [ -n "${DSB_URL:-}" ] && [ -n "${DSB_AUTH_TOKEN:-}" ] \
        || { echo "set DSB_SOCKET, or DSB_URL and DSB_AUTH_TOKEN, to reach the sandbox broker" >&2; exit 1; }
    curl -fsS --max-time 5 "${DSB_URL}/health" >/dev/null || { echo "broker ${DSB_URL} unhealthy" >&2; exit 1; }
fi
# No VLLM_API_KEY: vLLM enables key auth when it is set, and the readiness probe sends no key.
unset VLLM_API_KEY
export PYTHONUNBUFFERED=1
# The runners import their sibling score.py; library code comes from the environment.
export PYTHONPATH="${here}${PYTHONPATH:+:${PYTHONPATH}}"
cd "${repo}"
# aime_plain is the single-turn boxed-answer AIME (aime_plain.py); every other bench uses the harness.
script=run.py
[ "${bench}" = aime_plain ] && script=aime_plain.py
exec "${venv}/bin/python" "${here}/${script}" "${config}" "$@"
