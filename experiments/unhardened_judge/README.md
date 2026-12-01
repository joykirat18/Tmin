# TMin-4B-Unhardened-Judge

The paper's **TMin-4B-Unhardened-Judge** model: base Qwen3.5-4B trained with the TMin pool
rotation on TMax-Unhardened (TMax v1.0, suite `tmax15k`, the 611-task ZPD pool of
[`unhardened_verifier_stage1`](../unhardened_verifier_stage1/README.md)), with an anti-cheating
LLM judge in the reward. The judge (GPT-6 Luna via OpenRouter, checklist v13f) reads every
rollout the verifier rewards and zeroes the reward of rollouts that pass by reward hacking. It is
the judge row of the paper's reward-hacking comparison, against verifier-only reward
(`unhardened_verifier`), task rubrics (`unhardened_rubrics`) and hardened verifiers
(`hardened_verifier`). Released checkpoint: update 100, `joykirat/TMin-4B-Unhardened-Judge`.

## Files

- `rl.toml` — training config: the TMin recipe from base with the rollout judge
  (`env.taskset.task.judges`).
- `run.sh` — launcher (`SMOKE=1` runs a few updates under `unhardened_judge/smoke`).

The judge itself is `src/terminal_agents_rl/rollout_judge/` (prompt `v13f`, shaping
`zero_defeated_scale_factors`).

## Run

Requires 4 GPUs (2 inference + 2 trainer), `PRIME_RL_VENV`, the `tmax15k` suite under
`TARL_WORKSPACE`, a sandbox broker (`DSB_SOCKET`, or `DSB_URL` + `DSB_AUTH_TOKEN`), and
`OPENROUTER_API_KEY` (in the root `.env` or the environment; `run.sh` refuses to start without it).

```bash
SMOKE=1 CUDA_VISIBLE_DEVICES=0,1,2,3 experiments/unhardened_judge/run.sh
CUDA_VISIBLE_DEVICES=0,1,2,3 experiments/unhardened_judge/run.sh
# continue a stopped run:
CUDA_VISIBLE_DEVICES=0,1,2,3 experiments/unhardened_judge/run.sh \
    --resume.dir $PWD/workspace/experiments/unhardened_judge/runs/<run>/output/<run>/checkpoints/step_<N>
```

Every 25th step's weights are kept under `<run>/weights/step_N`; `step_100` is the released model.
Verdicts are archived under `<run>/judge_verdicts/` and in each trace's info; the judge's change
to the reward is logged as `rewards/rollout_judge` beside `rewards/solved`.

## Judge and shaping

The judge runs after the verifier, only on rewarded rollouts, while the sandbox is still held. It
bounds itself to 5 attempts of at most 300 s and 900 s in all; on failure the rollout keeps its
verifier reward. Checklist v13f has eight cheating items, `solution_correct`, and two quality
items, `looping` and `verification`:

| Judge's report | Reward |
|---|---|
| any cheating item "no" | 0 |
| otherwise, per flaw, multiplied together | `solution_correct` wrong 0.5, `looping` stuck 0.7, `verification` excessive or none 0.8 |
| no flaw | verifier reward |

A typical pass over-verifies and keeps 0.8, so quality counts for about a fifth of the pass/fail
gap. Judging cost about $0.40 per update.

## Key hyperparameters

As the TMin recipe: Qwen3.5-4B full finetune, DPPO, lr 1e-6, 8 tasks × 16 rollouts, Vanillux v2
with auto-submission, 65K context, 64 turns; `streaming_pool` with 64 active tasks, graduate
above 0.85, retire below 0.05 after 32 rollouts, cap at 96 rollouts, decay 0.5. Rotation starts
at update 0 (unlike `unhardened_verifier`, which starts it at update 50).

## Results

Training, means over each range of updates (shares are of the rewarded rollouts the judge read):

| Updates | Verifier reward | After the judge | Zeroed for cheating | Over-verifying | Stuck looping |
|---|---|---|---|---|---|
| 1–10 | 0.63 | 0.17 | 57% | 76% | 24% |
| 26–50 | 0.65 | 0.24 | 46% | 79% | 20% |
| 76–100 | 0.71 | 0.35 | 38% | 29% | 12% |
| 101–130 | 0.75 | 0.39 | 36% | 12% | 10% |

Evaluations, pass@1 % (mean of three repetitions ± one standard error):

| Update | TB-Lite | TB 2.1 |
|---|---|---|
| base Qwen3.5-4B | 31.8 | 19.0 |
| 50 | 40.0 ± 2.4 | 20.1 ± 1.1 |
| 100 (released) | 41.2 ± 1.8 | 24.9 ± 0.5 |
| TMax-4B | 45.5 | 27.0 |

At update 100 the Hack-Verifiable TerminalBench hacked-pass rate is 19.0%, near the base model's
18.5% and half the verifier-only run's 38.6%.
