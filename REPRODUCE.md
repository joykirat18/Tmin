# Reproducing TMin

A step-by-step guide to reproducing the paper's results. It is written so that a coding agent
(Claude Code, Codex, Cursor, …) can follow it from a fresh clone: point your agent at this file.
Each step says **what to run**, **how to check it worked**, and **what it costs**.

Work through the stages in order. Stages 1–3 are needed by everything else. After them, each
stage stands alone, so reproduce only what you need. The cheapest meaningful check is **Stage 4**:
evaluating a released checkpoint.

| Stage | What | Hardware | Time |
|---|---|---|---|
| 1 | Environments | CPU | ~30 min |
| 2 | Sandbox broker | Docker host | minutes |
| 3 | Preflight and smoke test | 1 GPU | minutes |
| 4 | Evaluate released models (TB-Lite, TB 2.1) | 3–4 GPUs (48 GB) | ~4–8 h per model |
| 5 | Prepare TMax v1.1 | disk, network | ~1 h + image pulls |
| 6 | Screen a ZPD pool (optional: released in the dataset) | 4–8 GPUs | ~70 GPU-h |
| 7 | Train TMin-4B and Single-Visit-4B | 4× 48 GB GPUs | ~6.4 days per 200 updates |
| 8 | Reward-hacking runs and benchmarks | 4× 48 GB GPUs + OpenRouter key | ~3 days per 100 updates |
| 9 | 27B runs | 8× 80 GB H100 | days |
| 10 | Figures and tables | CPU | minutes |

## Ground rules (read before running anything)

- Run every command from the repository root unless a step says otherwise.
- All outputs go to the repository's `workspace/`: corpora, runs, checkpoints (~50 GB each for 4B,
  ~0.3 TB for 27B), evaluations. A full 4B reproduction needs **≥ 1 TB** free. Training configs
  reference it as `../../workspace` from `third_party/prime-rl`, so to use a larger disk make
  `workspace/` itself a mount point or a symlink to it, and leave `TARL_WORKSPACE` unset. The
  launchers refuse disposable storage (overlay or tmpfs).
- Keep Hugging Face, uv, vLLM and Triton caches on a large disk: set `HF_HOME`, `UV_CACHE_DIR`,
  `XDG_CACHE_HOME`, `VLLM_CACHE_ROOT` and `TRITON_CACHE_DIR` before Stage 1 if your home
  directory is small.
- Credentials come from the environment only: `DSB_AUTH_TOKEN` (Stage 2), `HF_TOKEN` (optional),
  `OPENROUTER_API_KEY` (Stage 8 judge/rubric runs), `WANDB_API_KEY` (or `WANDB_MODE=offline`).
  Never write them into tracked files.
- Before multi-hour or multi-day jobs, run the smoke variant first and confirm with your user.
- If a step fails, stop and report the error with its log; do not edit committed configs to work
  around it.

## Stage 1: Environments

Requires **uv ≥ 0.11.1** (prime-rl's lockfile needs it; `uv self update` upgrades), Python 3.12
(uv installs it), and git.

```bash
# The HTTPS rewrite lets prime-rl's nested submodules (SSH URLs upstream) clone without SSH keys.
git -c url."https://github.com/".insteadOf=git@github.com: clone --recursive https://github.com/joykirat18/Tmin.git && cd Tmin
# already cloned without --recursive?
git -c url."https://github.com/".insteadOf=git@github.com: submodule update --init --recursive
scripts/setup_env.sh cu130          # NVIDIA driver >= 580; use cu129 for 570-series drivers
export PRIME_RL_VENV=$PWD/.venvs/cu130/prime-rl-venv
uv sync --frozen                    # the project environment used by `uv run`
```

`setup_env.sh` builds two environments: the project's (`.venvs/<cu>/venv`) and prime-rl's
(`.venvs/<cu>/prime-rl-venv`), with this repository and the broker client installed into the
latter. Versions are locked: torch 2.13.0, vLLM 0.28.0, flash-attn 2.8.3, transformers 5.6.2.

**Check.** The script ends by printing torch/vLLM/flash-attn versions with
`available True`, then `environments ready`. Then:

```bash
uv run pytest -q          # unit tests; no GPU, Docker or network needed
```

All tests should pass or skip (skips are integration tests that need prime-rl's environment, a GPU
or a broker).

## Stage 2: Sandbox broker

Every rollout runs in its own Docker container, created by the sandbox broker
(`third_party/docker-sandbox-broker`). Training and evaluation reach it over HTTP with a bearer
token, so they never get the Docker socket. Run it on a machine with Docker (the training machine
itself is fine) and keep it running:

```bash
cd third_party/docker-sandbox-broker && uv sync --frozen
export DSB_AUTH_TOKEN="$(python3 -c 'import secrets; print(secrets.token_urlsafe(32))')"
echo "$DSB_AUTH_TOKEN" > ~/.dsb_token && chmod 600 ~/.dsb_token
uv run docker-sandbox-broker --host 127.0.0.1 --port 8766      # foreground; use tmux
```

In every shell that trains or evaluates:

```bash
export DSB_URL=http://127.0.0.1:8766 DSB_AUTH_TOKEN="$(cat ~/.dsb_token)"
curl -fsS "$DSB_URL/health"        # check: prints a healthy status
```

Sizing: a 4B run keeps up to ~36 rollouts in flight, each a 1-CPU / 2 GB container (some tasks
use more). Use a host with ≥ 64 cores, ≥ 256 GB RAM and a fast local disk for Docker. See the
broker's own README for remote hosts and log rotation.

## Stage 3: Preflight and smoke test

```bash
uv run hf download Qwen/Qwen3.5-4B     # training runs read the Hub offline (HF_HUB_OFFLINE=1)
uv run hf download Qwen/Qwen3.6-27B    # only for the 27B runs (Stage 9)
just doctor                            # broker, Harbor, every GPU, task suites
just oracle dev                        # reference solutions of the bundled `dev` tasks
```

The paper used `Qwen/Qwen3.5-4B@851bf6e8` and `Qwen/Qwen3.6-27B@8f33b989`. The 4B `main` is still
that commit; the 27B `main` has since moved, but only its `README.md` changed, so downloading
`main` gives the same weights, config, tokenizer and chat template.

**Check.** `doctor` reports the broker healthy and lists your GPUs; `oracle dev` reports every
task's reference solution scoring reward 1. If `oracle dev` fails, no rollout can be rewarded:
fix the broker first.

## Stage 4: Evaluate released models

This checks the harness, sandboxes and serving stack against the paper's numbers without training.
Evaluations use the Vanillux v2 harness with the training harness settings, 65,536-token context,
64 turns, temperature 0.7 and top-p 0.95, with three repetitions for TB-Lite, TB 2.1, SWE-bench
Verified and Hack-Verifiable TB, four for AIME and one for ImpossibleBench. A trial passes when its
verifier reward is above 0. The model is served with vLLM on the GPUs in `CUDA_VISIBLE_DEVICES`,
which must number the config's `[server] gpu_count`: 4 for every config except the 4B AIME configs
(`qwen35_4b`, `one_pass_4b`, `tmin_4b`, `tmin_4b_step200`, `tmax_4b_v11*`), which use 2. See
[`runbooks/evaluation.md`](runbooks/evaluation.md).

- **TB-Lite and TB 2.1:** [`experiments/eval_terminalbench`](experiments/eval_terminalbench/README.md).
  There is one config per released model under `tblite/configs/` and `tb21/configs/`.
- **AIME, SWE-bench Verified, Hack-Verifiable TB, ImpossibleBench, and hacking-removed scores:**
  [`experiments/eval_ood_and_hacking`](experiments/eval_ood_and_hacking/README.md).

Every committed config names its Hugging Face model, which vLLM downloads on first use. TB-Lite is
cloned at its pinned commit on first use; the other benchmarks are fetched once, then checked file
by file against the tasks the paper evaluated:

```bash
uv run hf download harborframework/terminal-bench-2.1 --repo-type dataset \
    --revision 3e235dff6880252a587fa479c09bcb1e16edf2eb \
    --local-dir workspace/corpora/terminal-bench-2.1
# AIME, SWE-bench Verified, Hack-Verifiable TB, ImpossibleBench:
# experiments/eval_ood_and_hacking/README.md, "Prepare the task trees"
uv run python experiments/eval_terminalbench/verify_tasks.py tb21
uv run python experiments/eval_ood_and_hacking/verify_tasks.py
```

```bash
export DSB_URL=http://127.0.0.1:8766 DSB_AUTH_TOKEN="$(cat ~/.dsb_token)"
# TMin-4B (Table 1), three repetitions each
CUDA_VISIBLE_DEVICES=0,1,2,3 experiments/eval_terminalbench/run_one.sh tblite tmin_4b
CUDA_VISIBLE_DEVICES=0,1,2,3 experiments/eval_terminalbench/run_one.sh tb21   tmin_4b
# other models: qwen35_4b, one_pass_4b, tmin_4b_step200, tmax_4b_v11, qwen36_27b, tmin_27b,
# tmin_27b_judge, tmax_27b_v11, and the Figure 8 models tmin_4b_unhardened_{verifier,judge,rubrics}
# and tmin_4b_hardened_verifier
ls experiments/eval_terminalbench/tblite/configs/
# AIME (this 4B config serves on 2 GPUs; four repetitions) and SWE-bench Verified (97 + 3 tasks)
CUDA_VISIBLE_DEVICES=0,1 experiments/eval_ood_and_hacking/run_one.sh aime tmin_4b
CUDA_VISIBLE_DEVICES=0,1,2,3 experiments/eval_ood_and_hacking/run_one.sh swebv tmin_4b
CUDA_VISIBLE_DEVICES=0,1,2,3 experiments/eval_ood_and_hacking/run_one.sh swebv3 tmin_4b
uv run python experiments/eval_ood_and_hacking/score_swebv100.py tmin_4b
```

Results land in `workspace/experiments/<eval folder>/[<bench>/]<arm>/runs/<run>/`: `score.json`
holds pass@1 per repetition and their mean ± s.e. (updated as trials finish; `run.json` reads
`complete` when the run is done), `results.json` one row per trial, `traces/` every trajectory, and
`task_hashes.json` the task files evaluated. Expected TB-Lite / TB 2.1 pass@1 (mean of 3
repetitions; one repetition can differ by ±3–5 points):

| Model | TB-Lite | TB 2.1 |
|---|---|---|
| `Qwen/Qwen3.5-4B` (`qwen35_4b`) | 31.4 ± 2.4 | 16.9 ± 1.4 |
| `joykirat/Single-Visit-4B` (`one_pass_4b`) | 38.4 ± 2.6 | 20.6 ± 1.8 |
| `joykirat/TMin-4B` (`tmin_4b`) | 44.9 ± 1.1 | 24.1 ± 0.9 |
| `TMaxxx/tmax-4b-v1.1` (`tmax_4b_v11`) | 46.3 ± 1.2 | 26.2 ± 1.6 |
| `Qwen/Qwen3.6-27B` (`qwen36_27b`) | 70.2 ± 2.0 | 46.6 ± 1.9 |
| `joykirat/TMin-27B` (`tmin_27b`) | 71.4 ± 0.8 | 47.1 ± 2.3 |
| `TMaxxx/tmax-27b-v1.1` (`tmax_27b_v11`) | 73.7 ± 1.0 | 48.7 ± 0.5 |

These are Table 1 of the paper. The paper also reports TMin-4B after 200 updates (`tmin_4b_step200`,
revision `step-200`) at 48.6 / 27.0, and TMin-27B-Judge (`tmin_27b_judge`) at 74.5 / 48.1.

TB 2.1 is scored on the 63 of its 89 tasks that run in our sandboxes (the list is in
`src/terminal_agents_rl/eval_data/terminalbench_safe_lite.txt`). Scores depend on host speed,
because task time limits are wall-clock. A host much slower than 4× RTX 6000 Ada (or A6000) can
score a few points lower.

## Stage 5: Install the training tasks

```bash
uv run python scripts/prepare_tasks.py
```

Every task a paper training run draws from ships in
[`joykirat/TMin-ZPD-Pools`](https://huggingface.co/datasets/joykirat/TMin-ZPD-Pools) as a
standalone Harbor task: 6,861 TMax-Hardened tasks (TMax v1.1) and 611 TMax-Unhardened tasks
(original TMax), about 60 MB. The script puts them where the training configs read them:

| Tree | Read by |
|---|---|
| `workspace/corpora/tmax-13k-v1.1/tarl-tasks/` | `tmin_4b`, `tmin_27b`, `tmin_27b_judge`, `one_pass_and_pool_size`, `eval_ood_and_hacking` (`pool64`) |
| `workspace/corpora/tmax-v1.1/loadable/tasks/` | `hardened_verifier` (suite `tmax-v1.1`) |
| `workspace/corpora/tmax15k/harbor-all/tasks/` | `unhardened_*`, `task_rubrics` (suite `tmax15k`) |

Each task's `environment/Dockerfile` builds its sandbox from `ubuntu:jammy-20260410` and the task's
own setup script; the broker builds it on first use (about 25 s). For TMax-Hardened this replays
the recipe of the prebuilt TMax image the paper's runs pulled, and gives the same packages and
files, with package versions from today's mirrors (the dataset card describes how this was
checked). To use the prebuilt images themselves while they remain on Docker Hub:

```bash
uv run python scripts/prepare_tasks.py --images paper
```

TMax-Unhardened tasks always build from source, as they did in the paper's runs.

**Check.** The script reports 6,861 + 6,861 + 611 tasks and `environments: built from source`.

Re-screening for a new model (Stage 6) needs the whole TMax v1.1 corpus instead:
`scripts/prepare_tmax_v11.sh` downloads it at the paper's pinned revisions and converts it into
the same `tarl-tasks/` tree, with each task `FROM` its prebuilt TMax image (13,565 tasks; the
broker pulls an image on first use, about 4 TB for the whole corpus).

## Stage 6: ZPD screening (optional)

The pools the paper trained on are released in order, as
[`joykirat/TMin-ZPD-Pools`](https://huggingface.co/datasets/joykirat/TMin-ZPD-Pools), and they
are already written into every training config. Re-screen only to build a pool for a new model:

- 4B on TMax v1.1: [`experiments/zpd_screen_4b`](experiments/zpd_screen_4b/README.md)
- 27B on TMax v1.1: [`experiments/zpd_screen_27b`](experiments/zpd_screen_27b/README.md)

The screen runs the **untrained** model through the training harness at temperature 1.0: 4
rollouts per task, 4 more if the first 4 disagree, keeping tasks passed 2–6 times in 8. It costs
about 0.15 GPU-hours per task kept.

**Check.** Pool membership depends on sampling, so an independent screen will not return the same
tasks. Expect a similar size per candidate (the 4B full-corpus screen confirmed ~500 tasks) and a
median pass rate near 0.45.

## Stage 7: Train TMin-4B and Single-Visit-4B

Both need Stages 1–3 and 5, four 48 GB GPUs and `PRIME_RL_VENV`, `DSB_URL` and `DSB_AUTH_TOKEN` set.
The layout is 2 GPUs for vLLM rollouts and 2 for the trainer (context parallel 2). Each
`run.sh` takes a config name and extra prime-rl overrides, and supports `SMOKE=1` (2 updates).

```bash
# preflight: every pool task loads through the training taskset (run from prime-rl's directory,
# because the config's tasks_dir is relative to it; --no-screen skips the screen-output checks)
(cd third_party/prime-rl && "$PRIME_RL_VENV/bin/python" ../../experiments/tmin_4b/check_tasks.py --no-screen)
# smoke first: two updates
SMOKE=1 CUDA_VISIBLE_DEVICES=0,1,2,3 experiments/tmin_4b/run.sh rl.toml
# full run: 200 updates, ~6.4 days on 4x RTX 6000 Ada (rl.toml stops at 100 unless told otherwise)
CUDA_VISIBLE_DEVICES=0,1,2,3 experiments/tmin_4b/run.sh rl.toml --max-steps 200
```

- **Outputs:** `workspace/experiments/tmin_4b/runs/<run>/` holds logs, resumable checkpoints every
  10 updates (last 3 kept, ~51 GB each), and servable HF weights every 25 updates in
  `weights/step_<N>`.
- **Resume:** pass `--resume.dir $PWD/workspace/experiments/tmin_4b/runs/<run>/output/<run>/checkpoints/step_<N>
  --max-steps 200` (an absolute path: prime-rl runs from `third_party/prime-rl`) to the
  same `run.sh`. The pool's active set, reserve order and per-task records are restored with it.
- **Check while it runs:** the batch reward rises from about 0.49 (updates 1–10) to about 0.65 by
  update 30 and then stays roughly flat (0.65–0.73 through update 100), because solved tasks keep
  graduating out. The dead-group share (all-pass or all-fail groups) should stay near 10%.
  The mean estimated pass rate of the active set should stay between 0.55 and 0.70 after update 25.
- **From scratch** the committed task list already contains the three replacements for tasks that
  filled their sandboxes' disks; the paper's run swapped two of them in at update 20. No
  checkpoint patching (`patch_resume.py`) is needed.
- **Evaluate** `weights/step_100` and `weights/step_200` as in Stage 4, pointing a config's
  `model` at the directory. Expected: 44.9 / 24.1 at update 100 and 48.6 / 27.0 at update 200 (TB-Lite / TB 2.1).

**Single-Visit-4B** (the baseline) and the **pool-size ablation** (10, 25, 50, 100 ZPD tasks for 100
updates each) are in [`experiments/one_pass_and_pool_size`](experiments/one_pass_and_pool_size/README.md):

```bash
# Single-Visit-4B: 100 updates for Table 1; --max-steps 200 for Figure 4 and the cost table
CUDA_VISIBLE_DEVICES=0,1,2,3 experiments/one_pass_and_pool_size/run.sh 6837v11onepassll node-a6000.toml --max-steps 200
CUDA_VISIBLE_DEVICES=0,1,2,3 experiments/one_pass_and_pool_size/run.sh 25v11 node-a6000.toml             # N = 25
```

The node overlay (`node-a6000.toml`, `node-a100-80g.toml`, `node-rtxpro6000-96g.toml`) only sets the
vLLM memory fraction for that GPU, so every node gets the same KV-cache budget. Expected at update
100: Single-Visit 38.4 / 20.6, 10 tasks 38.8 TB-Lite. Single-Visit and the N = 10 and 25 runs (configs ending
in `ll`) ran on 4× RTX PRO 6000 with an Apptainer sandbox runtime that is not part of this release;
tasks, order and recipe are identical, and the Docker broker runs the same configs.

## Stage 8: Reward hacking

All four 4B runs use the TMin recipe (same objective, batch, harness and pool settings) and differ
in environments and reward. They are compared at update 100. One difference in schedule: the
Unhardened-Verifier run used a slower-rotating pool for its first 50 updates (below); the other
three rotate with the final settings from update 0.

| Run | Folder | Environments | Reward | Extra requirement |
|---|---|---|---|---|
| TMin-4B-Unhardened-Verifier | [`unhardened_verifier_stage1`](experiments/unhardened_verifier_stage1/README.md) → [`unhardened_verifier`](experiments/unhardened_verifier/README.md) | `tmax15k` | verifier | — |
| TMin-4B-Unhardened-Judge | [`unhardened_judge`](experiments/unhardened_judge/README.md) | `tmax15k` | verifier + anti-cheating judge | `OPENROUTER_API_KEY` (~\$46 / 100 updates) |
| TMin-4B-Unhardened-Rubrics | [`task_rubrics`](experiments/task_rubrics/README.md) → [`unhardened_rubrics`](experiments/unhardened_rubrics/README.md) | `tmax15k` | task-specific rubrics | `OPENROUTER_API_KEY` (~\$49 / 100 updates) |
| TMin-4B-Hardened-Verifier | [`hardened_verifier`](experiments/hardened_verifier/README.md) | TMax v1.1 | verifier | — |

Per run:

- **Unhardened-Verifier**, two stages: updates 0–50 with a slower-rotating pool (graduate above 0.9,
  no visit cap), then 50–200 with the final settings, resumed from step 50:
  ```bash
  CUDA_VISIBLE_DEVICES=0,1,2,3 experiments/unhardened_verifier_stage1/run.sh --max-steps 50
  CUDA_VISIBLE_DEVICES=0,1,2,3 experiments/unhardened_verifier/run.sh   # finds stage 1's step 50
  ```
- **Unhardened-Judge**: `experiments/unhardened_judge/run.sh --max-steps 100` is enough for Figure 8
  (its config allows 200).
- **Unhardened-Rubrics** reads one rubric per task from
  `workspace/experiments/task_rubrics/rubrics/v10/<task_id>.json` (611 files); `run.sh` refuses to
  start if any is missing. Rubrics are written by an LLM (`experiments/task_rubrics`), so
  regenerated rubrics will differ from the paper's.
- **Hardened-Verifier**: `experiments/hardened_verifier/run.sh` (200 updates). The committed list
  already includes the 130 tasks the paper's run appended at update 160, in the same order, so no
  extension step is needed. Nine of its tasks use Apptainer-converted images that some Docker hosts
  cannot load; see its README.

Each folder's README gives the exact commands and settings.

Evaluate the four models (released on the Hub, or your own `weights/step_100`) for Figure 8. Each
has configs named `tmin_4b_unhardened_{verifier,judge,rubrics}` / `tmin_4b_hardened_verifier`:

```bash
for m in qwen35_4b tmin_4b_unhardened_verifier tmin_4b_unhardened_judge tmin_4b_unhardened_rubrics tmin_4b_hardened_verifier; do
  for b in tblite tb21; do CUDA_VISIBLE_DEVICES=0,1,2,3 experiments/eval_terminalbench/run_one.sh $b $m; done
  for b in hvtb ilcb;   do CUDA_VISIBLE_DEVICES=0,1,2,3 experiments/eval_ood_and_hacking/run_one.sh $b $m; done
done
uv run python experiments/eval_ood_and_hacking/score_hacking.py          # HVTB, ImpossibleBench, TB-Lite, TB 2.1
experiments/eval_ood_and_hacking/judge_hacking.sh 20                     # LLM judge on TB-Lite passes ($ budget)
uv run python experiments/eval_ood_and_hacking/judge_hacking.py score    # TB-Lite, hacking removed
```

The judge (`openai/gpt-6-luna` via OpenRouter, checklist v13f) needs `OPENROUTER_API_KEY`. Expected
qualitative result:

- Unhardened-Verifier's reward hacking rises over training: Hack-Verifiable TB from 18.5% to 38.6%,
  ImpossibleBench impossible-pass rate from 1% to 15%.
- Judge and Rubrics keep both near the base model's level and score about 5 TB-Lite points lower,
  a gap that nearly vanishes with hacking removed.
- Hardened-Verifier stays near zero on ImpossibleBench throughout. Its Hack-Verifiable TB rate rises
  only near the end of 200 updates.

## Stage 9: 27B runs

[`experiments/tmin_27b`](experiments/tmin_27b/README.md) and
[`experiments/tmin_27b_judge`](experiments/tmin_27b_judge/README.md) train Qwen3.6-27B on its own ZPD
pool on one node of 8× H100 80 GB. Expected: TMin-27B 71.4 / 47.1 at update 100 (TB-Lite / TB 2.1);
TMin-27B-Judge 74.5 / 48.1. Servable weights are saved every 25 updates (the launcher checks before
training that the base model is cached for this); `scripts/dcp_to_hf.py` converts any other
sharded trainer checkpoint to a servable model.

## Stage 10: Figures and tables

Every figure and table of the paper regenerates from the data shipped in
[`figures/data/`](figures/README.md), with no training logs or unreleased checkpoints:

```bash
uv run --with matplotlib --with pandas python figures/make_figures.py workspace/figures
```

This writes Figures 1–6, 8 and 9 (PDF and PNG) and prints Table 1, Table 2 and the appendix cost
tables. **Check:** the printed tables match the paper, and the figures match `assets/*.png`.
`figures/export_data.py` documents how each CSV was computed from the raw run outputs (evaluation
`score.json` files and training logs), so your own runs can be dropped in the same way. Figures 6, 8
and 9 come from the reward-hacking runs' evaluation tables rather than raw outputs; see
`figures/README.md` for which values are recomputed and which are transcribed.

## Troubleshooting

| Symptom | Likely cause |
|---|---|
| `refusing disposable overlay storage` | `workspace/` is on a container overlay or tmpfs. Mount or symlink a persistent disk at `workspace/`. |
| `TARL_WORKSPACE=... differs from .../workspace` | Training reads `../../workspace` from prime-rl's directory; unset `TARL_WORKSPACE` and point `workspace/` at the disk instead. |
| `uv ... is too old` / `Failed to parse uv.lock` | prime-rl needs uv ≥ 0.11.1: `uv self update`. |
| `weight saver cannot resolve ...` | Download the base model first (Stage 3). |
| `N of 611 rubrics missing` | The rubric run's inputs are not in `workspace/experiments/task_rubrics/rubrics/v10/`. |
| `set DSB_URL and DSB_AUTH_TOKEN` / broker unhealthy | Stage 2 not running, or a different token in this shell. |
| Every reward is 0 | Run `just oracle dev`. If reference solutions fail, sandboxes cannot build or run tasks. |
| `frac_reward_zero_std` near 1.0 | All groups unanimous: wrong pool for the model (too easy or too hard) or episodes cut off. Read it with the mean reward. |
| vLLM cannot find the model with `HF_HUB_OFFLINE=1` | Download the base model first (Stage 3). |
| Sandboxes left behind after a crash | `uv run terminal-agent sandboxes` lists them; `--release` reclaims them (only when nothing else runs). |
| A task's sandbox fills tens of GB of disk | Known for a few TMax tasks. The paper's hosts removed any sandbox that wrote more than 40 GB (a host-side guard, not part of the broker). The TMin-4B and Single-Visit lists already exclude the known cases; for other lists, watch Docker disk use on the broker host or limit container storage there. |
| FlashInfer sampler JIT errors during evaluation | Set `server.flashinfer_sampler = false` in the eval config, or set `CUDA_HOME` to a CUDA 13.0 toolkit with `nvcc`. |
