#!/usr/bin/env bash
# Judge the TB-Lite passes behind the "TB-Lite, hacking removed" column (judge_table2.py):
#
#   experiments/eval_ood_and_hacking/judge_table2.sh BUDGET_DOLLARS
#
# Needs OPENROUTER_API_KEY (read from the repository's gitignored .env when present) and the
# prime-rl environment in PRIME_RL_VENV (default third_party/prime-rl/.venv).
set -euo pipefail
here="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
repo="$(cd -- "${here}/../.." && pwd)"
if [ -f "${repo}/.env" ]; then
    set -a
    # shellcheck disable=SC1091
    . "${repo}/.env"
    set +a
fi
export TARL_WORKSPACE="${TARL_WORKSPACE:-${repo}/workspace}"
export PYTHONPATH="${repo}/src:${repo}/third_party/prime-rl/src:${repo}/third_party/prime-rl/deps/verifiers"
export PYTHONUNBUFFERED=1
venv="${PRIME_RL_VENV:-${repo}/third_party/prime-rl/.venv}"
cd "${repo}/third_party/prime-rl"
exec "${venv}/bin/python" "${here}/judge_table2.py" judge "${1:?budget in dollars}"
