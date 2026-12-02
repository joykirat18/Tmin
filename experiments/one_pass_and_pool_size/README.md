# Single-Visit-4B baseline and the pool-size ablation

Two paper artifacts from the same TMin recipe, differing only in which tasks are trained on:

- **Single-Visit-4B** — the large-corpus baseline: Qwen3.5-4B makes one pass, in a random order, over
  all 6,837 loadable TMax v1.1 (TMax-Hardened) tasks, as in TMax. prime-rl's standard sampler, no
  ZPD screen, no active pool, no retirement; 100 updates. Released as
  [`joykirat/Single-Visit-4B`](https://huggingface.co/joykirat/Single-Visit-4B).
- **Pool-size ablation** — the TMin-4B recipe on nested ZPD pools of N = 10 / 25 / 50 / 100 TMax
  v1.1 tasks (seeded subsets of the 790-task ZPD pool from `zpd_screen_4b` / `tmin_4b`), 100
  updates each. Not released as models.

TB-Lite / TB 2.1 evaluations of these runs and the figures are in `../eval_terminalbench/`.

## Files

- `rl.template.toml` — the shared recipe; `make_subsets.py` renders it into one config per pool.
- `make_subsets.py` — writes the task subsets (`manifests/*.json`) and their configs
  (`configs/rl-n*.toml`). `python experiments/one_pass_and_pool_size/make_subsets.py` regenerates
  every committed manifest and config exactly.
- `configs/`
  - `rl-n6837v11onepassll.toml` — **Single-Visit-4B** as reported (`rl-n6837v11onepass.toml` is the
    same run without the `ll` hardware header / wandb names).
  - `rl-n10v11ll.toml`, `rl-n25v11ll.toml`, `rl-n50v11.toml`, `rl-n100v11.toml` — the pool-size
    points in the paper. `rl-n200v11.toml`, `rl-n400v11{,ll}.toml` are larger v1.1 pools;
    `rl-n100v11rand.toml` is a control (100 random v1.1 tasks, no pass-rate screen).
  - `rl-n10.toml`, `rl-n25.toml`, …, `rl-n611.toml`, `rl-n10s2.toml` — an earlier version of the
    ablation on TMax v1.0 (nested subsets of the 611-task v1.0 ZPD pool from
    `unhardened_verifier_stage1/select_tasks.py`). Not in the paper.
- `manifests/` — `tmax-v11-pool-790.txt` (the 790-task ZPD pool), `tmax-v11-pool-790-r1.txt` (the
  same after the first disk-filler swap, see `tmin_4b`), `tmax-v11-validated-loadable-6860.txt`
  (validated v1.1 tasks that Docker can load), and one manifest per run with its rule, seed and
  task list.
- `run.sh` — launches one run through `../_run_prime_rl.sh`.
- `node-a6000.toml`, `node-a100-80g.toml`, `node-rtxpro6000-96g.toml` — GPU-type overlays that set
  vLLM's memory share so each GPU type gets the same KV-cache budget (about 43 GB per inference
  card).
- `provenance.py` — writes `provenance/<host>-<time>.json` per launch (GPUs, driver, commits,
  package versions, broker, model snapshot).

The label suffix `ll` marks runs made on 4x RTX PRO 6000 96 GB cards with an Apptainer sandbox
runtime instead of Docker; tasks, order and recipe are identical (the config header lists the
differences). The agent budget is wall-clock, so this is recorded as a hardware deviation.

## Run

Requires four GPUs, the prime-rl environment and a remote sandbox broker:

```bash
scripts/setup_env.sh cu130                                            # once
export PRIME_RL_VENV=$PWD/.venvs/cu130/prime-rl-venv
export DSB_URL=http://<broker-host>:<port> DSB_AUTH_TOKEN=<token>      # sandbox broker

# Single-Visit-4B: 100 updates (the released model and Table 1); add --max-steps 200 to continue to the
# 200 updates that Figure 4 and the cost table report
CUDA_VISIBLE_DEVICES=0,1,2,3 experiments/one_pass_and_pool_size/run.sh 6837v11onepassll node-rtxpro6000-96g.toml
CUDA_VISIBLE_DEVICES=0,1,2,3 experiments/one_pass_and_pool_size/run.sh 6837v11onepassll node-rtxpro6000-96g.toml --max-steps 200
# pool-size ablation, e.g. N=50 on 4x A6000
CUDA_VISIBLE_DEVICES=0,1,2,3 experiments/one_pass_and_pool_size/run.sh 50v11 node-a6000.toml
# 2-step smoke test
SMOKE=1 CUDA_VISIBLE_DEVICES=0,1,2,3 experiments/one_pass_and_pool_size/run.sh 50v11 node-a6000.toml
```

- The v1.1 configs read the task tree at `workspace/corpora/tmax-13k-v1.1/tarl-tasks`
  (installed by `scripts/prepare_tasks.py`; the v1.0 configs read the `tmax15k` suite it also
  installs). The path is written relative to `third_party/prime-rl`,
  where prime-rl runs the orchestrator, so keep the workspace at `<repo>/workspace` (mount or
  symlink a larger disk there).
- `Qwen/Qwen3.5-4B` must be in the local Hugging Face cache (`run.sh` sets `HF_HUB_OFFLINE=1`).
- Outputs go to `workspace/experiments/one_pass_and_pool_size/n<LABEL>/runs/<run_id>/`. A
  resumable checkpoint is written every 10 steps (last three kept) and servable bf16 weights at
  steps 25/50/75/100 (`TARL_SAVE_WEIGHTS_EVERY=25`).
- Resume with an extra `--resume.dir $PWD/workspace/experiments/one_pass_and_pool_size/n<LABEL>/runs/<run_id>/output/<run_id>/checkpoints/step_<N>` (the path must
  end in `step_<N>`).

## Recipe / key hyperparameters

TMin-4B-Unhardened-Judge's recipe (`../unhardened_judge/rl.toml`) with the LLM judge removed, so
the reward is the verifier alone:

- Qwen3.5-4B from base, full-parameter, lr 1e-6, DPPO (TV divergence, threshold 0.1).
- 100 updates of 8 tasks x 16 rollouts; unanimous groups dropped at admission
  (`constant_trainer_batch_size`, as TMax's `--active_sampling`); `max_inflight` 36.
- 65,536-token context, 8,192 tokens per response, Vanillux v2 with auto-submit, 64 turns,
  1,140 s agent budget, 180 s per command.
- Pool runs: `streaming_pool` sampler, 64 active, graduate above 0.85, retire below 0.05 after
  >= 32 rollouts, at most 96 rollouts (6 visits) per task, decay 0.5. With N <= 64 every task is
  active from the start and nothing rotates.
- Single-Visit: no curriculum sampler; every task of `tmax-v11-validated-loadable-6860.txt` minus the
  23 known disk-filler tasks in it (`V11_DISK_FILLERS`), in one seeded shuffle (seed 20261101).
  The standard sampler would cycle only after the last task, far beyond 100 updates.

Nesting of the v1.1 subsets: N=200 is a seeded random 200 of the 790-task pool and each smaller N
a seeded subset of the next larger one (10 ⊂ 25 ⊂ 50 ⊂ 100 ⊂ 200 ⊂ 790). N=400 is N=200 plus 200
more from the swapped pool, with `tmin_4b/replacements.json`'s second swap applied in place.

Disk-filler tasks (sandboxes that write tens of GB without bound; sandboxes have no disk quota, so
the broker host's disk guard removes them) are excluded or swapped out.

## Results (paper)

| Model | Update | TB-Lite | TB 2.1 |
|---|---|---|---|
| Single-Visit-4B | 100 | 38.4 | 20.6 |
| TMin-4B (790-task ZPD pool, for reference) | 100 | 44.9 | 24.1 |

The pool-size results (10/25/50/100 ZPD tasks) are the paper's pool-size figure, produced by
`figures/make_figures.py` (data in `figures/data/pool_size.csv`) from the TB-Lite / TB 2.1
evaluations.
