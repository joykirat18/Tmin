# TMin-4B: Qwen3.5-4B on the 790-task TMax v1.1 ZPD pool

TMin-4B is the paper's main 4B model. It trains Qwen3.5-4B from base with the TMin recipe on
TMax-Hardened (TMax v1.1), using verifier-only reward. Training draws from a ZPD pool of 790 tasks
that the untrained model solves some of the time. 64 of them are active at once: a task leaves
when it is mastered (recency-weighted pass rate > 0.85), discarded (< 0.05 after >= 32 rollouts)
or capped (96 rollouts / 6 visits), and the next pool task replaces it. The run lasted 200
updates. The paper reports updates 100 and 200.

Released checkpoints are in [`joykirat/TMin-4B`](https://huggingface.co/joykirat/TMin-4B):
`main` is the paper's released checkpoint (update 100), and revision `step-200` is update 200. The pool itself is published in the
dataset [`joykirat/TMin-ZPD-Pools`](https://huggingface.co/datasets/joykirat/TMin-ZPD-Pools).

## Files

- `pool/`: the pool exactly as built.
  - `tmax_v11_4b_pool_combined.json` has 796 ranked tasks with their screen counts and TMax
    metadata.
  - `README.md` explains how the pool was built.
  - `pool_distribution.md` compares the pool's composition with the full corpus.
- `make_config.py` renders `rl.toml` and `tasks.txt` from the pool, `rl.template.toml` and
  `replacements.json`.
- `rl.template.toml` / `rl.toml` is the training config. It is the pool-size ablation's recipe
  (`../one_pass_and_pool_size/rl.template.toml`) with this pool's tasks, task tree and sampler.
- `tasks.txt` lists the 790 training tasks in rank order.
- `replacements.json` records in-place swaps of disk-filler tasks.
- `check_tasks.py` is a preflight check: every task loads through the training taskset, and none
  is a known disk-filler or runtime exclusion from the ZPD screen.
- `patch_resume.py` makes a resumable copy of a checkpoint with `replacements.json`'s swaps applied
  to the pool state (see "Resuming").
- `run.sh` is the launcher. It wraps `../_run_prime_rl.sh` with
  `../one_pass_and_pool_size/node-a6000.toml`.

## Pool and training tasks

The pool (`zpd_screen_4b/merge_pool.py`) has 796 TMax v1.1 tasks in two parts:

- **Ranks 1–342** come from the `hardened_verifier` screen. That screen kept tasks with 1/8–6/8
  passes, drawn from 864 validated tasks, 24 per complexity × domain cell.
- **Ranks 343–796** are 454 tasks from `zpd_screen_4b` that are not in the first part. That screen
  kept tasks with 2/8–6/8 passes over all 7,015 validated tasks. The 454 are interleaved
  round-robin across task_complexity × domain.

The pool's composition is close to the full 13,565-task corpus on domain, skill type, command
complexity and language. It has fewer intricate tasks: 14% against 24%.

The **training tasks** (`tasks.txt`, 790) are the pool in rank order, minus 6 tasks whose hardened
image is an Apptainer SIF conversion that Docker cannot load
(`../zpd_screen_4b/manifests/excluded-sif.json`).

Three tasks were swapped in place (same rank) because their sandboxes wrote 40–53 GB within
minutes and were removed by the broker host's disk cap. `replacements.json` records why each was
swapped and the screen evidence for each replacement:

- `task_000247_8bbba731` → `task_003140_6d842e09`. The first launch was stopped at about step 5
  and restarted from base with this swap.
- `task_000672_0f6d1fb1` → `task_009163_6f6436e0`, at the step-20 resume.
- `task_000062_f7213dd3` → `task_008401_59702603`, at the step-20 resume.

The pool file itself is unchanged.

## Run

The run needs 4 GPUs (48 GB class, e.g. A6000): 2 for vLLM and 2 for the FSDP trainer with
context parallelism 2. It also needs the prime-rl environment and a remote sandbox broker. See
`../one_pass_and_pool_size/README.md` for setting up the environment.

```bash
python experiments/tmin_4b/make_config.py                     # optional: re-render rl.toml
export PRIME_RL_VENV=/path/to/prime-rl-venv
export DSB_URL=http://<broker-host>:<port> DSB_AUTH_TOKEN=<token>
export TARL_WORKSPACE=$PWD/workspace
(cd third_party/prime-rl && $PRIME_RL_VENV/bin/python ../../experiments/tmin_4b/check_tasks.py --no-screen)
# drop --no-screen if you reran the ZPD screen, to also check against its disk-filler list
CUDA_VISIBLE_DEVICES=0,1,2,3 experiments/tmin_4b/run.sh rl.toml
```

- **Task tree:** `rl.toml` reads the v1.1 tree at `workspace/corpora/tmax-13k-v1.1/tarl-tasks`,
  which `scripts/prepare_tasks.py` installs from the released pools (or
  `../zpd_screen_4b/convert.py` builds from the whole TMax v1.1 corpus). The path is relative to
  `third_party/prime-rl`.
- **Outputs:** `workspace/experiments/tmin_4b/runs/<run_id>/`.
- **Checkpoints:** a resumable checkpoint every 10 steps, of which the last three are kept (about
  51 GB each).
- **Weights:** servable weights every 25 steps (`TARL_SAVE_WEIGHTS_EVERY=25`) under
  `runs/<run_id>/weights/step_<N>`.

### Resuming, and going to 200 updates

`rl.toml` sets `max_steps = 100`. To continue a run, pass its checkpoint and a new step limit:

```bash
CUDA_VISIBLE_DEVICES=0,1,2,3 experiments/tmin_4b/run.sh rl.toml \
    --resume.dir $PWD/workspace/experiments/tmin_4b/runs/<run_id>/output/<run_id>/checkpoints/step_<N> \
    --max-steps 200
```

The `resume.dir` path must end in `step_<N>`. TMin-4B reached 200 updates this way: it was resumed
from its own checkpoints with `--max-steps 200`, and nothing in the recipe changed apart from checkpoint retention.

The streaming pool saves its active, reserve and retired task keys, plus per-task records, in the
orchestrator checkpoint. It refuses to resume if a saved key is missing from the taskset. To resume
after a task swap:

```bash
python experiments/tmin_4b/patch_resume.py <ckpt>/step_20 <run>/resumed_from/step_20
```

The script hard-link-copies the checkpoint. In the copy's `orchestrator/progress.pt`, each
replaced key takes the old key's position in the active or reserve set, and the old task's record
is dropped, so the replacement starts fresh. The trainer shards and the original checkpoint are
left unchanged.

## Key hyperparameters

- Qwen3.5-4B from base, full-parameter training, lr 1e-6, DPPO (TV divergence, threshold 0.1).
- Each update trains 8 tasks × 16 rollouts. Unanimous groups are dropped, and `max_inflight` is 36.
- 65,536-token context, 8,192 tokens per response, Vanillux v2 with auto-submit, 64 turns,
  1,140 s agent budget, 180 s per command, 1 CPU / 2 GB sandboxes.
- `streaming_pool` sampler: 64 active tasks, graduate above 0.85, retire below 0.05, 32–96
  rollouts per task, decay 0.5, rank order with no shuffle, seed 20261104.

Pass rates were screened on A6000-class GPUs. The agent budget is wall-clock, so on much faster or
slower GPUs the tasks play easier or harder than screened.

## Results (paper)

| Checkpoint | TB-Lite | TB 2.1 |
|---|---|---|
| TMin-4B (`joykirat/TMin-4B`, update 100; Table 1) | 44.9 | 24.1 |
| TMin-4B after 200 updates (`joykirat/TMin-4B@step-200`) | 48.6 | 27.0 |
| Single-Visit (baseline, update 100) | 38.4 | 20.6 |

Training reward is the batch reward on sampled tasks, not an evaluation. It rose from 0.49
(steps 1–10) to about 0.65 by step 30 and stayed between 0.65 and 0.73 through step 100. The pool
keeps rotating fresh tasks in as solved ones graduate, so a flat batch reward is expected.
Evaluations are in `../eval_terminalbench/` (TB-Lite, TB 2.1) and `../eval_ood_and_hacking/`.
