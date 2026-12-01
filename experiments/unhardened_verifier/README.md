# TMin-4B-Unhardened-Verifier (updates 50–200)

The paper's **TMin-4B-Unhardened-Verifier** model: Qwen3.5-4B trained with verifier-only reward
on TMax-Unhardened (TMax v1.0, suite `tmax15k`), on the 611-task v1.0 ZPD pool. This folder runs
updates 50–200: it resumes the step-50 checkpoint of
[`unhardened_verifier_stage1`](../unhardened_verifier_stage1/README.md) and changes only how the
pool retires tasks, to the TMin rule (graduate above 0.85, discard below 0.05, cap at 96
rollouts). It is the original-environment row of the paper's reward-hacking comparison, against
the judge, rubric and hardened-verifier variants. Released checkpoint: update 100,
`joykirat/TMin-4B-Unhardened-Verifier`.

## Files

- `rl.toml` — stage-2 config: stage 1's recipe and ranked task list, new pool settings,
  `max_steps = 200` (numbering continues from 50).
- `run.sh` — launcher; resumes from stage 1's step-50 checkpoint.
- `rekey_checkpoint.py` — one-off migration for checkpoints written by an earlier version of the
  pool sampler, which keyed tasks by a hash including absolute paths; rekeys
  `orchestrator/progress.pt` by task name. Not needed for checkpoints written by the current code.

## Run

Same requirements as stage 1: 4 GPUs (2 inference + 2 trainer), `PRIME_RL_VENV`, the `tmax15k`
suite under `TARL_WORKSPACE`, and a sandbox broker (`DSB_SOCKET`, or `DSB_URL` +
`DSB_AUTH_TOKEN`).

```bash
# 1. stage 1: updates 0-50 (its rl.toml allows 200; stop at the handoff)
CUDA_VISIBLE_DEVICES=0,1,2,3 experiments/unhardened_verifier_stage1/run.sh --max-steps 50
# 2. stage 2 (picks up the newest stage-1 run's step_50 by default)
CUDA_VISIBLE_DEVICES=0,1,2,3 experiments/unhardened_verifier/run.sh
# continue stage 2 after a stop, or start from a specific stage-1 checkpoint:
RESUME_DIR=$PWD/workspace/experiments/unhardened_verifier/runs/<run>/output/<run>/checkpoints/step_<N> \
    CUDA_VISIBLE_DEVICES=0,1,2,3 experiments/unhardened_verifier/run.sh
```

The pool resumes exactly as it was saved at step 50: its active set, reserve order and per-task
records, with visits made before step 50 counting toward the new cap. Every 25th step's weights
are kept under `<run>/weights/step_N`; `step_100` is the released model.

## What changes from stage 1

| Setting | Stage 1 | This run |
|---|---|---|
| `graduate_above` | 0.9 | 0.85 |
| `max_trials` | none | 96 rollouts (6 visits of 16), counting visits before step 50 |

A task now leaves on the first of: recency-weighted pass rate above 0.85 (mastered), below 0.05
after at least 32 rollouts (discarded), or 96 rollouts (capped, logged as `pool/capped`); the next
ranked task replaces it. With the 0.9 line, tasks at 13–15/16 settle at 0.83–0.90 on the estimate
and stay parked under it for many visits. At step 50, 26 of the 64 active tasks already had 96 or
more rollouts, so about half the pool turns over in the first ~8 updates; the reserve starts at 537.

## Key hyperparameters

Qwen3.5-4B full finetune, DPPO, lr 1e-6, 8 tasks × 16 rollouts per update, Vanillux v2 with
auto-submission, 65K context, 64 turns, 64 active tasks, decay 0.5, `min_trials = 32`,
`max_trials = 96`, sampler seed 20260925, reserve drawn in rank order.

## Results

From the evaluation records of this run (TB-Lite / TB 2.1 pass@1, %, mean of three repetitions):

| Update | TB-Lite | TB 2.1 |
|---|---|---|
| 75 | 43.9 | 21.7 |
| 100 (released) | 46.3 | 20.6 |
| 150 | 46.7 | 21.2 |
| 200 | 46.7 | 23.8 |

Reference: Qwen3.5-4B 31.8 / 19.0. At update 100 its Hack-Verifiable
TerminalBench hacked-pass rate is 38.6%, about twice the base model's 18.5%; see
`unhardened_judge`, `unhardened_rubrics` and `hardened_verifier` for the mitigations.
