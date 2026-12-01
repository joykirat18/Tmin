# TerminalBench evaluations (TB-Lite and TB 2.1), paper figures and cost table

Evaluates every paper model on **TerminalBench-Lite** (TB-Lite, 85 tasks) and **TerminalBench 2.1**
(TB 2.1, the 63 tasks in `src/terminal_agents_rl/eval_data/terminalbench_safe_lite.txt`) through the
same Vanillux v2 harness the models were trained with. It produces the TB-Lite / TB 2.1 columns of
the paper's main results table, the training-curve figure (`fig:passes`, multiple passes over a
small pool against one pass over a large one), the pool-size figure (`fig:pool-size`), the
dead-group figure (Figure 1, `fig:dead-groups`), the recipe figure (Figure 2, `fig:recipe`), the
appendix pool-composition and task-selection figures, and the cost table (Table 1).

## Files

- `tblite/run.py`, `tb21/run.py` — runners: serve the model with vLLM (via
  `terminal_agents_rl.eval_server`), run every task three times in broker sandboxes, score.
- `tblite/score.py`, `tb21/score.py` — pass@1 (reward > 0 passes; a trial with no verdict counts as
  0), mean and standard error over repetitions. Re-score with `python score.py RUN_DIR`.
- `tblite/configs/*.toml`, `tb21/configs/*.toml` — one config per model (below).
- `make_configs.py` — renders all configs from one template; edit it rather than the configs.
- `run_one.sh` — runs one evaluation.
- Figures: `fig1_dead_groups.py`, `fig2_recipe.py` (+ `fig2_data.py`), `fig_passes.py`,
  `fig_pool_size.py`, `plot_limo.py`, `plot_limo_seen.py`, `plot_training_curve.py`,
  `plot_compute.py`, `plot_dead_groups.py`, `plot_task_selection.py`, `plot_pool_composition.py`;
  shared style in `f4p_style.py`.
- Analysis inputs: `run_costs.py` (per-update wall-clock and rollouts -> `analysis/run_costs.csv`),
  `tasks_seen.py` (unique tasks drawn by update 100 -> `analysis/tasks_seen.csv`),
  `make_cost_table.py` (Table 1 -> `analysis/cost_table.{md,tex}`).

## Configs

| Config | Model | Revision |
|---|---|---|
| `qwen35_4b` | `Qwen/Qwen3.5-4B` | pinned commit |
| `tmin_4b_step100` | `joykirat/TMin-4B` (update 100) | `step-100` |
| `tmin_4b` | `joykirat/TMin-4B` (update 200) | `main` |
| `one_pass_4b` | `joykirat/One-Pass-4B` (update 100) | `main` |
| `tmax_4b_v10`, `tmax_4b_v11`, `tmax_4b_v11_step{100,200}` | `allenai/tmax-4b`; `TMaxxx/tmax-4b-v1.1` (released, and its updates 100 and 200) | pinned commits |
| `pool_size_n{10,25,50,100}` | local weights of the pool-size ablation runs (not released) | — |
| `qwen36_27b` | `Qwen/Qwen3.6-27B` | pinned commit |
| `tmin_27b` | `joykirat/TMin-27B` (update 100) | `main` |
| `tmin_27b_judge` | `joykirat/TMin-27B-Judge` (update 110) | `main` |
| `tmax_27b_v11_step{100,200}` | `TMaxxx/tmax-27b-v1.1` (its updates 100 and 200) | pinned commits |

`revision` is passed to vLLM's `--revision`. A `model` starting with `workspace/` is a local weights
directory under `TARL_WORKSPACE` (training saves servable weights every 25 updates under
`workspace/experiments/<run>/runs/<RUN_ID>/weights/step_N`). For the pool-size configs, replace
`RUN_ID` with your run's id. To evaluate any other checkpoint (e.g. an intermediate point of a
training curve), add an entry to `make_configs.py` with arm `<name>_step<N>`; the figure scripts
read arms named `tmin_4b_step{25..200}`, `one_pass_4b_step{25,50,100}`,
`pool_size_n{10,25,50,100,200,400}_step100` and `pool_size_n100_random_step100`.

## Run

```bash
export DSB_URL=... DSB_AUTH_TOKEN=...      # sandbox broker (or DSB_SOCKET for a local one)
export TARL_WORKSPACE=$PWD/workspace       # persistent: outputs, task trees, local weights
CUDA_VISIBLE_DEVICES=0,1,2,3 experiments/eval_terminalbench/run_one.sh tblite tmin_4b_step100
CUDA_VISIBLE_DEVICES=0,1,2,3 experiments/eval_terminalbench/run_one.sh tb21 tmin_4b_step100
```

- Every config serves on 4 GPUs: 4B models at data parallel 4; 27B models at tensor parallel 2 x
  data parallel 2 (80 GB GPUs) with the Qwen3.6 chat renderer of their training runs.
- TB-Lite is cloned at the pinned commit into `workspace/corpora/tblite` on first use. TB 2.1 must
  be downloaded first: Hugging Face dataset `harborframework/terminal-bench-2.1` at the revision in
  the config, into `workspace/corpora/terminal-bench-2.1` (so tasks sit in `.../tasks/<name>/`).
- Results go to `$TARL_WORKSPACE/experiments/eval_terminalbench/{tblite,tb21}/<arm>/runs/<run>/`.
  The runner refuses overlay/tmpfs workspaces. `PRIME_RL_VENV` names the Python environment
  (default `third_party/prime-rl/.venv`). `--rerun RUN_DIR` reruns the trials of a finished run that got no verdict.
- Figures: `uv run --no-project --with matplotlib python experiments/eval_terminalbench/<script>.py`
  (see each docstring for extra packages); outputs go to
  `$TARL_WORKSPACE/experiments/eval_terminalbench/analysis/`. `run_costs.py`, `tasks_seen.py`,
  `plot_dead_groups.py` and `fig2_data.py` name the paper runs' directories; substitute your own.

## Settings

Shared by every config, and matching the training harness: Vanillux v2 with auto-submit and
output-marker submission, 65,536-token context, 64 turns, 8,192 tokens per response, context
warning off; temperature 0.7, top_p 0.95; 120 s per command; each task's own time limits and
resources; three repetitions (seeds 42, 43, 44); 36 concurrent trials. Task time limits are
wall-clock, so load per serving replica affects scores: keep 4 replicas x 9 trials (or scale
`concurrency` with `data_parallel_size`) when comparing against the numbers below.

## Results

pass@1 (%), mean over evaluation repetitions.

| Model | TB-Lite | TB 2.1 |
|---|---|---|
| Qwen3.5-4B (no RL) | 31.4 | 16.9 |
| TMax-4B (v1.0) | 42.7 | 24.3 |
| TMax-4B v1.1 (released) | 44.3 | 25.4 |
| One-Pass-4B (update 100) | 38.4 | 20.6 |
| TMin-4B (update 100) | 44.9 | 24.1 |
| TMin-4B (update 200) | 48.6 | 27.0 |
| TMax-27B v1.1 (its update 100) | 71.8 | 47.1 |
| TMin-27B (update 100) | 71.4 | 47.1 |
| TMin-27B-Judge (update 110) | 74.5 | 48.1 |

TMin-4B at update 100 is pooled over two evaluations (six repetitions); the two three-repetition
runs gave 46.3 and 43.5 on TB-Lite, so single-run gaps of 2-3 points are within run-to-run noise
(GPU sampling is not bit-reproducible). Each training run is one seed.
