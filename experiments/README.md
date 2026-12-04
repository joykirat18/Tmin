# Experiments

Entry points, committed configurations and analysis scripts for every result in
*TMin: Efficiently Post-Training Terminal Agents Enables Studying Reward Hacking with
Academic Compute*. Generated artifacts (runs, checkpoints, rollouts, evaluation
output) are written to `workspace/experiments/<folder>/`, or to
`${TARL_WORKSPACE}/experiments/<folder>/` when `TARL_WORKSPACE` is set.

Each folder has its own README with the exact commands, hardware and settings.

## Training and task selection

| Folder | Paper artifact | Released model / data |
|---|---|---|
| [`zpd_screen_4b`](zpd_screen_4b/README.md) | ZPD screen of Qwen3.5-4B on TMax-Hardened (v1.1): the 790-task pool | [`joykirat/TMin-ZPD-Pools`](https://huggingface.co/datasets/joykirat/TMin-ZPD-Pools) |
| [`zpd_screen_27b`](zpd_screen_27b/README.md) | ZPD screen of Qwen3.6-27B on TMax-Hardened | [`joykirat/TMin-ZPD-Pools`](https://huggingface.co/datasets/joykirat/TMin-ZPD-Pools) |
| [`tmin_4b`](tmin_4b/README.md) | TMin-4B (Qwen3.5-4B, verifier reward, 200 updates) | [`joykirat/TMin-4B`](https://huggingface.co/joykirat/TMin-4B) (`main` = update 100, the paper's checkpoint; `step-200` = update 200) |
| [`tmin_27b`](tmin_27b/README.md) | TMin-27B (Qwen3.6-27B, 8xH100, update 100) | [`joykirat/TMin-27B`](https://huggingface.co/joykirat/TMin-27B) |
| [`tmin_27b_judge`](tmin_27b_judge/README.md) | TMin-27B-Judge (verifier + anti-cheating judge) | [`joykirat/TMin-27B-Judge`](https://huggingface.co/joykirat/TMin-27B-Judge) |
| [`one_pass_and_pool_size`](one_pass_and_pool_size/README.md) | Single-Visit-4B baseline; pool-size ablation (10/25/50/100 ZPD tasks) | [`joykirat/Single-Visit-4B`](https://huggingface.co/joykirat/Single-Visit-4B) |
| [`unhardened_verifier_stage1`](unhardened_verifier_stage1/README.md) | TMin-4B-Unhardened-Verifier, updates 0–50; builds the 611-task TMax v1.0 ZPD pool | — |
| [`unhardened_verifier`](unhardened_verifier/README.md) | TMin-4B-Unhardened-Verifier, updates 50–200 (verifier-only reward on TMax-Unhardened) | [`joykirat/TMin-4B-Unhardened-Verifier`](https://huggingface.co/joykirat/TMin-4B-Unhardened-Verifier) (update 100) |
| [`unhardened_judge`](unhardened_judge/README.md) | TMin-4B-Unhardened-Judge (verifier + anti-cheating judge, checklist v13f) | [`joykirat/TMin-4B-Unhardened-Judge`](https://huggingface.co/joykirat/TMin-4B-Unhardened-Judge) (update 100) |
| [`task_rubrics`](task_rubrics/README.md) | Per-task rubrics generated from task prompt, image and verifier | — |
| [`unhardened_rubrics`](unhardened_rubrics/README.md) | TMin-4B-Unhardened-Rubrics (verifier + rubric reward) | [`joykirat/TMin-4B-Unhardened-Rubrics`](https://huggingface.co/joykirat/TMin-4B-Unhardened-Rubrics) (update 100) |
| [`hardened_verifier`](hardened_verifier/README.md) | TMin-4B-Hardened-Verifier (verifier-only reward on TMax-Hardened) | [`joykirat/TMin-4B-Hardened-Verifier`](https://huggingface.co/joykirat/TMin-4B-Hardened-Verifier) (update 100) |

## Evaluation

| Folder | Paper artifact |
|---|---|
| [`eval_terminalbench`](eval_terminalbench/README.md) | TB-Lite and TerminalBench 2.1 results; paper figures and cost table |
| [`eval_ood_and_hacking`](eval_ood_and_hacking/README.md) | AIME 24/25, SWE-bench Verified, HVTB, ImpossibleBench; "hacking removed" judge relabeling |
| [`eval_hvtb`](eval_hvtb/README.md) | Hack-Verifiable TerminalBench (HVTB) benchmark definition |
| [`eval_impossiblebench`](eval_impossiblebench/README.md) | ImpossibleBench (impossible LiveCodeBench) benchmark definition |

Reference models used in the comparisons: `Qwen/Qwen3.5-4B`, `Qwen/Qwen3.6-27B`,
`TMaxxx/tmax-4b-v1.1`, `TMaxxx/tmax-27b-v1.1`.

## The TMin recipe in brief

From the TMax corpus of containerized terminal tasks, screen a ZPD (Zone of
Proximal Difficulty) pool of tasks the untrained model solves some of the time
(1–6 of 8 rollouts in the first screen, 2–6 of 8 in the full-corpus screens).
Keep 64 tasks active; each update trains 8 tasks x 16 rollouts with DPPO
(prime-rl backend, Vanillux v2 harness, 65K context, 64 turns). A task leaves
the active set when its recency-weighted pass rate exceeds 0.85 (mastered),
falls below 0.05 after at least 32 rollouts (discarded), or after 96 rollouts /
6 visits (capped); the next pool task replaces it. The Single-Visit baseline
instead makes one pass over all 6,837 loadable TMax v1.1 tasks in random order.

## Shared pieces

- [`_run_prime_rl.sh`](_run_prime_rl.sh) — the launcher every training `run.sh`
  calls: checks the visible GPU count against the config, claims an immutable
  run directory, picks free ports, writes a provenance record and runs
  prime-rl's `rl`.
- [`_pythonpath/sitecustomize.py`](_pythonpath/sitecustomize.py) — registers the
  streaming-pool task sampler (`terminal_agents_rl.curriculum_pool`) in every
  prime-rl process. Training `run.sh` scripts put this directory on
  `PYTHONPATH` and set `TARL_REGISTER_STREAMING_POOL=1`.

## Common environment

- `CUDA_VISIBLE_DEVICES` — the GPUs a run may use; the count must match the
  config (`num_infer_gpus + num_train_gpus` for training).
- `TARL_WORKSPACE` — where outputs, task corpora and weights live (default
  `<repo>/workspace`). Must be persistent storage.
- `PRIME_RL_VENV` — the prime-rl Python environment
  (default `third_party/prime-rl/.venv`).
- Sandboxes come from the sandbox broker: set `DSB_URL` (or `DSB_SOCKET` for a
  local Unix socket) and `DSB_AUTH_TOKEN`.
- Monitoring credentials (e.g. `WANDB_API_KEY`) and judge API keys are read
  from the environment or the gitignored root `.env`.
