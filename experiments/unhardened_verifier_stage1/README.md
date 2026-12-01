# TMin-4B-Unhardened-Verifier, stage 1 (updates 0–50) and the 611-task TMax v1.0 ZPD pool

Stage 1 of **TMin-4B-Unhardened-Verifier**: Qwen3.5-4B trained with verifier-only reward on
TMax-Unhardened (the original TMax corpus, v1.0, suite `tmax15k`), on a screened pool of tasks
the 4B policy already solves sometimes. This folder also builds that pool: the ranked 611-task
v1.0 ZPD list (`select_tasks.py`) that every TMax-Unhardened run in the paper trains on
(`unhardened_verifier`, `unhardened_judge`, `unhardened_rubrics`) and that the older v1.0
pool-size configs in `one_pass_and_pool_size` subsample. Its step-50 checkpoint is the starting
point of [`unhardened_verifier`](../unhardened_verifier/README.md), which runs updates 50–200
with the paper's pool-rotation rule; the released model `joykirat/TMin-4B-Unhardened-Verifier`
is update 100 of that continuation.

## Files

- `rl.toml` — the training config (200 steps configured; only steps 0–50 are used downstream).
- `smoke.toml` — a three-update smoke of the same recipe with a four-task pool and harsh
  thresholds, to exercise retirement, refill and resume.
- `run.sh` — launcher (`SMOKE=1` runs `smoke.toml`).
- `select_tasks.py` — builds the ranked 611-task list from earlier RL traces.

## The pool (`select_tasks.py`)

`select_tasks.py` pools per-task pass counts from the traces of earlier Qwen3.5-4B RL runs on
TMax v1.0 and keeps tasks in the learning band (1/8 to 12/16 pooled): 432 tasks. It then adds a
reserve of 179 tasks no 4B run had seen but where 9B runs passed 25–99%. The ranking is: 4B
tasks with two or more passes, then those with one, then the 9B reserve, each tier shuffled
with a fixed seed (20260925). `env.taskset.tasks` loads the list in that order, and the loader
refuses a name the suite does not hold.

The traces it reads come from earlier internal runs that are not part of this release, so the
script documents the selection rather than being re-runnable; its output is committed as the
task list in `rl.toml` (each task's evidence went to
`workspace/experiments/unhardened_verifier_stage1/selection.json`).

## Run

Requires 4 GPUs (2 vLLM inference + 2 trainer; A6000-class 48 GB or larger), the prime-rl
environment (`PRIME_RL_VENV`, default `third_party/prime-rl/.venv`), the `tmax15k` suite under
the workspace (`TARL_WORKSPACE`, default `workspace/`), and a sandbox broker (`DSB_SOCKET`, or
`DSB_URL` + `DSB_AUTH_TOKEN`).

Only updates 0–50 of this stage feed the paper's model: stop there, and continue with
[`../unhardened_verifier`](../unhardened_verifier/README.md), which resumes from step 50 with the
final pool settings.

```bash
CUDA_VISIBLE_DEVICES=0,1,2,3 experiments/unhardened_verifier_stage1/run.sh --max-steps 50
SMOKE=1 CUDA_VISIBLE_DEVICES=0,1,2,3 experiments/unhardened_verifier_stage1/run.sh
# continue after a stop:
CUDA_VISIBLE_DEVICES=0,1,2,3 experiments/unhardened_verifier_stage1/run.sh \
    --resume.dir $PWD/workspace/experiments/unhardened_verifier_stage1/runs/<run>/output/<run>/checkpoints/step_<N>
```

`run.sh` puts `experiments/_pythonpath/sitecustomize.py` on `PYTHONPATH` and sets
`TARL_REGISTER_STREAMING_POOL=1`, which registers the `streaming_pool` sampler in every process
the launcher starts. Every 25th step's weights are kept as a servable model under
`<run>/weights/step_N` (`TARL_SAVE_WEIGHTS_EVERY`). Optimizer checkpoints are kept every 10
updates and permanently every 50, so `checkpoints/step_50` survives for stage 2; the run can be
stopped once it is written.

A saved weight directory omits the base model's `mtp.*` multi-token-prediction weights, which
serving does not use without speculative decoding, and carries an explicit `lm_head`.

## Key hyperparameters

- Qwen3.5-4B, full finetune, DPPO (TV divergence, threshold 0.1), lr 1e-6.
- 8 tasks × 16 rollouts per update; unanimous groups dropped at admission
  (`constant_trainer_batch_size`).
- Vanillux v2 harness with auto-submission, 65,536-token context, 64 turns, 8,192 tokens per
  response, temperature 1.0.
- `streaming_pool` sampler: 64 active tasks; a task graduates when its recency-weighted pass
  rate (decay 0.5) exceeds 0.9, or retires under 0.05, after at least 32 rollouts; the next
  ranked task replaces it. Stage 2 lowers graduation to 0.85 and adds a 96-rollout cap.

## Notes

- The smoke checks that the pool state (active keys, reserve, retired tasks, per-task records)
  survives a resume: the orchestrator logs "Resumed curriculum state" and the reserve continues
  from where it was saved.
- Run alone past update 50 with the 0.9 graduation line, this stage's pool kept drilling tasks
  parked at 13–15/16 passes, and TB-Lite fell from 0.424 at step 75 to 0.388 at step 100. That is
  why the paper's recipe continues from step 50 with the rotation of `unhardened_verifier`.
