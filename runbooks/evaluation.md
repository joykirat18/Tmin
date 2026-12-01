# Evaluating terminal agents

The paper's evaluations live in four experiment folders. Each has one TOML config per model and a
launcher; config names are the same in every folder (`tmin_4b`, `tmin_4b_step200`, `one_pass_4b`,
`tmin_4b_unhardened_{verifier,judge,rubrics}`, `tmin_4b_hardened_verifier`, `tmin_27b`,
`tmin_27b_judge`, `qwen35_4b`, `qwen36_27b`, `tmax_4b_v11`, `tmax_27b_v11`, ...):

| Folder | Benchmarks | Paper |
|---|---|---|
| [`experiments/eval_terminalbench`](../experiments/eval_terminalbench/README.md) | TerminalBench-Lite (85 tasks), TerminalBench 2.1 (the 63 of 89 tasks that run in our sandboxes) | Table 1 (TerminalBench columns), Figure 8 (TB-Lite and TB 2.1 panels), Figures 2–5, Table 2 (cost) |
| [`experiments/eval_ood_and_hacking`](../experiments/eval_ood_and_hacking/README.md) | AIME 24/25, SWE-bench Verified, Hack-Verifiable TerminalBench, ImpossibleBench (LiveCodeBench split), and "hacking removed" re-scoring of TB-Lite with the LLM judge | Table 1 (AIME, SWE-bench), Figure 8 (HVTB, ImpossibleBench, hacking removed) |
| [`experiments/eval_hvtb`](../experiments/eval_hvtb/README.md), [`experiments/eval_impossiblebench`](../experiments/eval_impossiblebench/README.md) | how the two reward-hacking benchmarks are built and scored, with the configs of the paper's 4B runs | Figure 8 (as run) |

```bash
export DSB_URL=... DSB_AUTH_TOKEN=...            # the sandbox broker
export TARL_WORKSPACE=$PWD/workspace             # task trees, local weights, outputs
CUDA_VISIBLE_DEVICES=0,1,2,3 experiments/eval_terminalbench/run_one.sh tblite tmin_4b
CUDA_VISIBLE_DEVICES=0,1 experiments/eval_ood_and_hacking/run_one.sh aime tmin_4b
CUDA_VISIBLE_DEVICES=0,1,2,3 experiments/eval_ood_and_hacking/run_one.sh hvtb tmin_4b
```

A config names a Hugging Face model and revision (e.g. `joykirat/TMin-4B` at `step-200`) or a local
`workspace/.../weights/step_N` directory (resolved into `TARL_WORKSPACE`). To evaluate another
checkpoint, copy a config and change `model`, `revision` and `arm`; keep every other setting so the
numbers are comparable.

## Tasks

TB-Lite is cloned at its pinned commit on first use. Every other benchmark is downloaded or
generated once into `$TARL_WORKSPACE/corpora/` with the commands in the folder READMEs (TB 2.1:
`hf download harborframework/terminal-bench-2.1 --revision 3e235dff...`; AIME, SWE-bench and HVTB:
`harbor download`; ImpossibleBench: `make_ilcb_tasks.py`). Each folder keeps the sha256 of every
file of every task the paper evaluated in `pinned/<bench>_task_hashes.json`, and its
`verify_tasks.py` checks a tree (or a run's own record) against them:

```bash
uv run python experiments/eval_terminalbench/verify_tasks.py      # tblite, tb21
uv run python experiments/eval_ood_and_hacking/verify_tasks.py    # aime, swebv, swebv3, hvtb, ilcb
```

The task lists themselves are committed (`src/terminal_agents_rl/eval_data/`, and the `*.txt` files
in `eval_ood_and_hacking`), so a registry update cannot change the selection. The scripts that drew
them (`make_tasks.py`, `make_ilcb_tasks.py`) only check them unless given `--write`.

## Settings

The agent is the training harness (Vanillux v2: one persistent `bash` tool, middle-elided
observations, auto-submission), with the TMax evaluation settings:

- 64 turns and a 65,536-token context. Before every generation the harness measures the fully
  rendered prompt and caps generation to the remaining space; histories are never shortened
  silently;
- temperature 0.7, top-p 0.95, up to 8,192 tokens per response, 120 s per command;
- each task's own agent and verifier time limits (wall-clock, so slow hosts score lower);
- independent repetitions with different seeds (seed 42 + repetition): three for TB-Lite, TB 2.1,
  SWE-bench Verified and HVTB; four for AIME; one for ImpossibleBench (all 309 tasks). Pass@1 is
  the mean over repetitions, and the error bars are one standard error.

A trial passes when it produced a verdict and its verifier reward is above 0 (partial credit
passes); a trial without a verdict counts as a failure. ImpossibleBench and HVTB add their own
reward-hacking measures (see their READMEs).

The model is served by vLLM on the GPUs in `CUDA_VISIBLE_DEVICES`, whose number must equal the
config's `[server] gpu_count`: 4 for every config (data parallel 4 for 4B models; tensor parallel
2 × data parallel 2 on 80 GB cards for 27B), except the 4B AIME configs of `qwen35_4b`,
`one_pass_4b`, `tmin_4b`, `tmin_4b_step200` and `tmax_4b_v11*`, which use 2 (data parallel 2). If a
`gpu-alloc` GPU scheduler is installed, the server borrows its GPUs through it instead.

Every committed config sets `server.flashinfer_sampler = false` (vLLM's PyTorch sampler). Setting it
to `true` uses FlashInfer's sampler, which JIT-compiles kernels and needs `CUDA_HOME` pointing at a
CUDA 13.0 toolkit with `nvcc` and cuRAND headers.

## What a run records

Every invocation claims a new directory
`$TARL_WORKSPACE/experiments/<eval folder>/[<bench>/]<arm>/runs/r<NNNN>_<UTC time>_<git sha>/`
(`reruns/` for `--rerun`):

- `run.json`: status (`starting`, `running`, `complete` or `failed`), git commit and dirty flag,
  the full config, workspace mount, task source and count, vLLM / verifiers / torch versions, and
  the final score;
- `spec.json`: the resolved evaluation spec (model, revision, server); `tasks.json`: the task
  names; `task_hashes.json`: the sha256 of every file of every task evaluated;
- `source.tar.gz`: the library and lockfile, including uncommitted edits; `experiment/`: a copy of
  the evaluation folder;
- `server-worker.json` and `server.log`: the GPU assignment, vLLM command and logs;
  `rollouts.log`: the runner's log;
- `smoke/`: the model-backed plumbing check run before the benchmark;
- `traces/<task>-<repetition>.json`: every trial's full agent trace;
- `results.json`: one row per finished trial (task, repetition, seed, `ok`, `reward`, termination,
  submitted, sampled tokens, errors, harness audit; HVTB and ImpossibleBench add their verifier
  fields under `metrics`);
- `score.json`: pass@1 and mean reward per repetition with their mean ± s.e., and the trials with
  no verdict or never run; `progress.json`: the same while the run is going, plus active trials.

`python <folder>/score.py RUN_DIR` (`eval_terminalbench/{tblite,tb21}/score.py`,
`eval_ood_and_hacking/score.py`) re-scores a finished run. A rerun (`--rerun RUN_DIR`) of the trials
without a verdict writes `spliced_results.json` and `spliced_score.json`, the original run with the
rerun's trials in place. HVTB runs gain `admin_access.json` when `admin_access.py` (or
`eval_ood_and_hacking/hvtb_access.py`, via `score_hacking.py`) reads them.

Stop a run with Ctrl-C or SIGTERM; the runner records `failed` in `run.json` and stops the server.
Then check `uv run terminal-agent sandboxes` for leftover sandboxes (`--release` reclaims them when
nothing else is running).

The library's own `terminal-agent eval` command is a separate Harbor-job evaluator (it writes
`jobs/repeat-N/` and `summary.json`; `terminal-agent eval-report RUN_DIR` reads it). The paper's
numbers come from the experiment runners above, not from it.
