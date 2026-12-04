# Instructions for coding agents

You are working in the TMin repository: the code for the paper *TMin: Efficiently Post-Training
Terminal Agents Enables Studying Reward Hacking with Academic Compute*.

- **To reproduce results, follow [`REPRODUCE.md`](REPRODUCE.md) step by step.** It says what to run,
  what each step should print, and which numbers to expect.
- [`README.md`](README.md) explains the pieces and maps every `experiments/` folder to the paper.
- Each `experiments/<name>/README.md` documents one run: its config, launcher and results.

## Rules

- **Outputs go to `workspace/`** (or `$TARL_WORKSPACE`): corpora, runs, checkpoints, evaluations,
  logs. It is git-ignored. Never write generated files elsewhere in the tree, and never symlink
  run outputs into it.
- **Never commit credentials.** Read `OPENROUTER_API_KEY` (judge and rubric rewards),
  `DSB_AUTH_TOKEN` (sandbox broker) and `HF_TOKEN` from the environment or a git-ignored `.env`.
- **Do not edit a committed config to reinterpret a finished run.** Copy it, or override fields on
  the command line (`run.sh` passes extra arguments to prime-rl).
- **Ask before long or expensive jobs.** A 4B training run takes days on four GPUs; screening and
  evaluations take hours. Run the smoke variant first (`SMOKE=1` where a `run.sh` supports it).
- **The training processes never touch Docker directly.** Sandboxes come from the broker via
  `DSB_SOCKET` or `DSB_URL` plus `DSB_AUTH_TOKEN`. `terminal-agent sandboxes --release` reclaims
  containers left by a crashed run; use it only when nothing else is running.

## Code conventions

- Python 3.12, dependencies with `uv` (never pip into the project environment), lint and format
  with `ruff`, cognitive complexity ≤ 10 (`complexipy`). `just check` runs all of them plus the tests.
- Library code lives in `src/terminal_agents_rl/`; prime-rl/verifiers plugins in `src/tarl_*`;
  experiment-specific code in `experiments/<name>/`.
- prime-rl and verifiers are pinned inside `third_party/prime-rl`. Work in prime-rl's environment
  with `UV_PROJECT_ENVIRONMENT="$PRIME_RL_VENV"`, and run its integration tests with
  `just check-verifiers`.
- Tests use `pytest-describe`: a test name is a sentence about behaviour.
- Anything reproducing the TMax recipe says so in a comment, with the value TMax uses.
