prime_rl_venv := env_var_or_default("PRIME_RL_VENV", "third_party/prime-rl/.venv")

[doc("Fetch submodules and build both Python environments (see scripts/setup_env.sh).")]
setup cu="cu130":
    # The HTTPS rewrite lets nested submodules declared with SSH URLs clone without SSH keys.
    git -c url."https://github.com/".insteadOf=git@github.com: submodule update --init --recursive
    scripts/setup_env.sh {{cu}}

[doc("Run the project test suite.")]
test *ARGS:
    uv run pytest {{ARGS}}

[doc("Run lint checks.")]
lint:
    uv run ruff check .
    uv run ruff format --check .

[doc("Format project Python.")]
format:
    uv run ruff format .

[doc("Report cognitive complexity of project code.")]
complexity:
    uv run complexipy src --exclude "**/suites/*/tasks/**" --max-complexity-allowed 10

[doc("Every source check, in the order they usually fail.")]
check: lint complexity test

[doc("Preflight: broker, Harbor, GPUs, task suites.")]
doctor:
    uv run terminal-agent doctor

[doc("Solve a task suite with its own reference solutions and verify the rewards.")]
oracle suite="dev":
    uv run terminal-agent oracle {{suite}}

[doc("Train any prime-rl config directly. Paper runs use experiments/<name>/run.sh instead.")]
rl config devices="0,1,2,3" *ARGS:
    #!/usr/bin/env bash
    set -euo pipefail
    # Resolved before the cd: the config is named relative to the repository root,
    # and the venv default is too, but prime-rl must be run from its own directory.
    config="$(realpath "{{config}}")"
    venv="$(realpath -m "{{prime_rl_venv}}")"
    echo "prime-rl: $(basename "${config}") on GPU(s) {{devices}}"
    cd third_party/prime-rl
    CUDA_VISIBLE_DEVICES="{{devices}}" UV_PROJECT_ENVIRONMENT="${venv}" \
        uv run --no-sync rl @ "${config}" {{ARGS}}

# verifiers is vendored inside the prime-rl submodule and pinned there, so it is
# not in this project's environment. These tests skip under `just check` and run
# here, which is also the environment a prime-rl rollout uses.
[doc("Run the verifiers / prime-rl integration tests in prime-rl's environment.")]
check-verifiers:
    UV_PROJECT_ENVIRONMENT="{{prime_rl_venv}}" uv run --no-sync --with pytest-spec \
        --project third_party/prime-rl pytest \
        tests/test_verifiers_runtime.py tests/test_verifiers_harness.py \
        tests/test_verifiers_v2.py \
        tests/test_verifiers_rollouts.py \
        tests/test_verifiers_collection.py \
        tests/test_verifiers_scoring.py \
        tests/test_verifiers_oracle.py \
        tests/test_curriculum_pool.py \
        tests/test_rollout_judge_plugin.py \
        tests/test_task_rubric.py \
        -p no:randomly --spec
