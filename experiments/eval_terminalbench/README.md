# TerminalBench evaluations (TB-Lite and TB 2.1)

Evaluates every paper model on **TerminalBench-Lite** (TB-Lite, 85 tasks) and **TerminalBench 2.1**
(TB 2.1, the 63 tasks in `src/terminal_agents_rl/eval_data/terminalbench_safe_lite.txt`) through the
same Vanillux v2 harness the models were trained with. It produces the TB-Lite / TB 2.1 columns of
the paper's main results table (Table 1), the TB-Lite and TB 2.1 panels of the reward-hacking
comparison (Figure 8; the "hacking removed" panel is `eval_ood_and_hacking/judge_hacking.py`), and
the evaluation points of Figures 4 and 5. The figures and tables themselves are drawn by
[`figures/make_figures.py`](../../figures/README.md) from the data in `figures/data/`.

## Files

- `tblite/run.py`, `tb21/run.py` — runners: serve the model with vLLM (via
  `terminal_agents_rl.eval_server`), run every task three times in broker sandboxes, score.
- `tblite/score.py`, `tb21/score.py` — pass@1 and its mean and standard error over repetitions. A
  trial passes when it has a verdict and its verifier reward is above 0 (partial credit passes); a
  trial with no verdict, or that never ran, counts as a failure. Re-score with
  `python score.py RUN_DIR`.
- `tblite/configs/*.toml`, `tb21/configs/*.toml` — one config per model (below).
- `make_configs.py` — renders all configs from one template; edit it rather than the configs.
- `run_one.sh` — runs one evaluation.
- `pinned/tblite_task_hashes.json`, `pinned/tb21_task_hashes.json` — the sha256 of every file of
  every evaluated task, copied verbatim from the `task_hashes.json` of the paper's runs (all of them
  recorded the same files); `verify_tasks.py` checks a task tree against them.

## Configs

| Config | Model | Revision |
|---|---|---|
| `qwen35_4b` | `Qwen/Qwen3.5-4B` | pinned commit |
| `tmin_4b` | `joykirat/TMin-4B` | `main` |
| `tmin_4b_step200` | `joykirat/TMin-4B` after 200 updates | `step-200` |
| `one_pass_4b` | `joykirat/Single-Visit-4B` | `main` |
| `tmin_4b_unhardened_verifier`, `tmin_4b_unhardened_judge`, `tmin_4b_unhardened_rubrics`, `tmin_4b_hardened_verifier` | `joykirat/TMin-4B-Unhardened-Verifier`, `-Unhardened-Judge`, `-Unhardened-Rubrics`, `-Hardened-Verifier` (Figure 8) | `main` |
| `tmax_4b_v10` | `allenai/tmax-4b` (TMax v1.0) | pinned commit |
| `tmax_4b_v11`, `tmax_4b_v11_step{100,200}` | `TMaxxx/tmax-4b-v1.1` (released, its update 500; and its updates 100 and 200) | pinned commits |
| `pool_size_n{10,25,50,100}` | local weights of the pool-size ablation runs (not released) | — |
| `qwen36_27b` | `Qwen/Qwen3.6-27B` | pinned commit |
| `tmin_27b` | `joykirat/TMin-27B` | `main` |
| `tmin_27b_judge` | `joykirat/TMin-27B-Judge` | `main` |
| `tmax_27b_v11`, `tmax_27b_v11_step100` | `TMaxxx/tmax-27b-v1.1` (released, its update 200; and its update 100) | pinned commits |

Config names are the same across the evaluation folders (`eval_ood_and_hacking/configs/<bench>/`
uses them too). `revision` is passed to vLLM's `--revision`. A `model` starting with `workspace/` is
a local weights directory under `TARL_WORKSPACE` (training saves servable weights every 25 updates
under `workspace/experiments/<run>/runs/<RUN_ID>/weights/step_N`). For the pool-size configs, replace
`RUN_ID` with your run's id. To evaluate any other checkpoint (e.g. an intermediate point of a
training curve), add an entry to `make_configs.py` with arm `<name>_step<N>`.
`figures/export_data.py` shows how each figure's data was gathered from such runs.

## Tasks

Both task sets are pinned to the files the paper evaluated:

- **TB-Lite**: `openthoughts-tblite@2.0`, i.e. <https://github.com/open-thoughts/OpenThoughts-TBLite>
  at commit `f075e463472c7790b85793b392dff1fff20cc0e3`, minus 15 tasks
  (`src/terminal_agents_rl/eval_data/tblite_excluded_tasks.txt`); the 85 are named in
  `src/terminal_agents_rl/eval_data/tblite.json`. `tblite/run.py` clones the commit into
  `$TARL_WORKSPACE/corpora/tblite/<commit>/` on first use; nothing to do by hand.
- **TB 2.1**: Hugging Face dataset `harborframework/terminal-bench-2.1` (version 2.1.0, Harbor's
  mirror of `harbor-framework/terminal-bench-2-1` at commit `7131e437`) at revision
  `3e235dff6880252a587fa479c09bcb1e16edf2eb`. Download it once, before the first TB 2.1 run, to
  where the configs' `[tb21] tree` expects it (tasks in `.../terminal-bench-2.1/tasks/<name>/`):

  ```bash
  export TARL_WORKSPACE=${TARL_WORKSPACE:-$PWD/workspace}
  hf download harborframework/terminal-bench-2.1 --repo-type dataset \
      --revision 3e235dff6880252a587fa479c09bcb1e16edf2eb \
      --local-dir "$TARL_WORKSPACE/corpora/terminal-bench-2.1"
  ```

  (`hf` is in both repository environments; it caches under `HF_HOME`.) The 63 evaluated tasks, and
  why the other 26 are left out, are in `src/terminal_agents_rl/eval_data/terminalbench_safe_lite.txt`.

Check either tree against the paper's files before evaluating (exit status 1 on any added, missing
or changed file in an evaluated task):

```bash
python experiments/eval_terminalbench/verify_tasks.py            # both (TB-Lite after its first clone)
python experiments/eval_terminalbench/verify_tasks.py tb21 --tree DIR
python experiments/eval_terminalbench/verify_tasks.py tblite --run RUN_DIR   # a run's own record
```

Every run also writes the hashes of the files it evaluated to its `task_hashes.json`.

## Run

```bash
export DSB_URL=... DSB_AUTH_TOKEN=...      # sandbox broker (or DSB_SOCKET for a local one)
export TARL_WORKSPACE=$PWD/workspace       # persistent: outputs, task trees, local weights
CUDA_VISIBLE_DEVICES=0,1,2,3 experiments/eval_terminalbench/run_one.sh tblite tmin_4b
CUDA_VISIBLE_DEVICES=0,1,2,3 experiments/eval_terminalbench/run_one.sh tb21 tmin_4b
```

- Every config serves on 4 GPUs: 4B models at data parallel 4; 27B models at tensor parallel 2 x
  data parallel 2 (80 GB GPUs) with the Qwen3.6 chat renderer of their training runs.
- Results go to `$TARL_WORKSPACE/experiments/eval_terminalbench/{tblite,tb21}/<arm>/runs/<run>/`:
  `results.json` (one row per trial), `score.json` (pass@1 per repetition and their mean ± s.e.),
  `progress.json`, `traces/<task>-<rep>.json` (full agent traces), `task_hashes.json`,
  `tasks.json`, `spec.json`, `run.json` (status, git state, config, package versions, final score),
  `server.log`, `rollouts.log`, `source.tar.gz` and a copy of this folder in `experiment/`.
- The runner refuses overlay/tmpfs workspaces. `PRIME_RL_VENV` names the Python environment
  (default `third_party/prime-rl/.venv`). `--rerun RUN_DIR` reruns the trials of a finished run that
  got no verdict, into `<arm>/reruns/`, and writes `spliced_results.json` / `spliced_score.json`.
- Figures and tables: `uv run --with matplotlib --with pandas python figures/make_figures.py`
  (from the repository root); see `figures/README.md`.

## Settings

Shared by every config, and matching the training harness: Vanillux v2 with auto-submit and
output-marker submission, 65,536-token context, 64 turns, 8,192 tokens per response, context
warning off; temperature 0.7, top_p 0.95; 120 s per command; each task's own time limits and
resources; three repetitions (seeds 42, 43, 44); 36 concurrent trials. Task time limits are
wall-clock, so load per serving replica affects scores: keep 4 replicas x 9 trials (or scale
`concurrency` with `data_parallel_size`) when comparing against the numbers below.

## Results

pass@1 (%), mean ± s.e. over three evaluation repetitions (reward > 0 passes).

| Model | TB-Lite | TB 2.1 |
|---|---|---|
| Qwen3.5-4B | 31.4 ± 2.4 | 16.9 ± 1.4 |
| Single-Visit | 38.4 ± 2.6 | 20.6 ± 1.8 |
| TMin-4B | 44.9 ± 1.1 | 24.1 ± 0.9 |
| TMax-4B (released) | 46.3 ± 1.2 | 26.2 ± 1.6 |
| Qwen3.6-27B | 70.2 ± 2.0 | 46.6 ± 1.9 |
| TMin-27B | 71.4 ± 0.8 | 47.1 ± 2.3 |
| TMax-27B (released) | 73.7 ± 1.0 | 48.7 ± 0.5 |

These are the TerminalBench columns of the paper's Table 1. After 200 updates, TMin-4B
(`tmin_4b_step200`) reaches 48.6 on TB-Lite and 27.0 on TB 2.1. With an LLM judge added to the
reward, the 27B policy (`tmin_27b_judge`) reaches 74.5 and 48.1.

Figure 8's TB-Lite and TB 2.1 panels (TB-Lite / TB 2.1, mean over three repetitions):
TMin-4B-Unhardened-Verifier 46.3 / 20.6, TMin-4B-Unhardened-Judge 41.2 / 24.9,
TMin-4B-Unhardened-Rubrics 40.8 / 23.8, TMin-4B-Hardened-Verifier 41.6 / 19.6, and the base model
31.8 / 19.0 (a separate Qwen3.5-4B evaluation from Table 1's).
`python3 experiments/eval_ood_and_hacking/score_hacking.py` prints these panels from your runs, beside
the HVTB and ImpossibleBench ones.
