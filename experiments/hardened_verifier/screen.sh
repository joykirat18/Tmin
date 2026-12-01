#!/usr/bin/env bash
# Screen the balanced TMax v1.1 candidates with untrained Qwen3.5-4B (screen.toml):
#
#   experiments/hardened_verifier/screen.sh
#
# The vLLM replicas use the number of GPUs its config's [server] names (8 for screen.toml, 4 for
# screen_2.toml); set CUDA_VISIBLE_DEVICES to that many cards. Sandboxes come from the broker
# (DSB_SOCKET, or DSB_URL + DSB_AUTH_TOKEN). SCREEN_CONFIG names
# another config in this directory (screen_2.toml screens the second candidate batch). To continue a
# stopped screen:
#
#   screen.sh --resume workspace/experiments/hardened_verifier/screen/runs/<run>
set -euo pipefail
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
repo="$(cd "${here}/../.." && pwd)"
extra=("$@")
if [ "${#extra[@]}" -eq 2 ]; then extra[1]="$(realpath "${extra[1]}")"; fi
cd "${repo}"
export TARL_WORKSPACE="${repo}/workspace"
export PYTHONPATH="${repo}/src:${repo}/third_party/prime-rl/src:${repo}/third_party/prime-rl/deps/verifiers:${PYTHONPATH:-}"
export PYTHONUNBUFFERED=1
cd third_party/prime-rl
UV_PROJECT_ENVIRONMENT="${PRIME_RL_VENV:-.venv}" uv run --no-sync python "${here}/screen.py" "${here}/${SCREEN_CONFIG:-screen.toml}" "${extra[@]}"
